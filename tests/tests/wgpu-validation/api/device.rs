/// Test that if another error occurs reentrantly in the [`wgpu::Device::on_uncaptured_error`]
/// handler, this does not result in a deadlock (as a previous implementation would have had).
#[cfg(not(target_family = "wasm"))] // test needs wgpu::Device: Send + Sync to achieve reentrance
#[test]
fn recursive_uncaptured_error() {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use std::sync::Arc;

    const ERRONEOUS_TEXTURE_DESC: wgpu::TextureDescriptor = wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 10,
        },
        mip_level_count: 0,
        sample_count: 0,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };

    let (device, _queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());

    let errors_seen: Arc<AtomicU32> = Arc::default();
    let handler = Arc::new({
        let errors_seen = errors_seen.clone();
        let device = device.clone();
        move |_error| {
            let previous_count = errors_seen.fetch_add(1, Relaxed);
            if previous_count == 0 {
                // Trigger another error recursively
                _ = device.create_texture(&ERRONEOUS_TEXTURE_DESC);
            }
        }
    });

    // Trigger one error which will call the handler
    device.on_uncaptured_error(handler);
    _ = device.create_texture(&ERRONEOUS_TEXTURE_DESC);

    assert_eq!(errors_seen.load(Relaxed), 2);
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn poll_does_not_panic_when_fence_reports_device_loss() {
    use std::sync::{Arc, Mutex};

    for poll_type in [wgpu::PollType::wait_indefinitely(), wgpu::PollType::Poll] {
        let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
        unsafe { device.as_hal::<wgpu::hal::api::Noop>() }
            .unwrap()
            .set_fence_behavior(wgpu::hal::noop::FenceBehavior::HoldAt(0));

        let events = Arc::new(Mutex::new(Vec::new()));
        device.set_device_lost_callback({
            let events = Arc::clone(&events);
            move |reason, _| {
                events
                    .lock()
                    .unwrap()
                    .push(("lost", reason == wgpu::DeviceLostReason::Unknown))
            }
        });

        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, &[1, 2, 3, 4]);
        queue.submit([]);

        buffer.slice(..).map_async(wgpu::MapMode::Read, {
            let events = Arc::clone(&events);
            move |res| events.lock().unwrap().push(("mapped", res.is_err()))
        });
        queue.on_submitted_work_done({
            let events = Arc::clone(&events);
            move || events.lock().unwrap().push(("work_done", true))
        });

        unsafe { device.as_hal::<wgpu::hal::api::Noop>() }
            .unwrap()
            .set_fence_behavior(wgpu::hal::noop::FenceBehavior::Lost);

        let expected = match poll_type {
            wgpu::PollType::Wait { .. } => wgpu::PollStatus::WaitSucceeded,
            wgpu::PollType::Poll => wgpu::PollStatus::Poll,
        };
        assert_eq!(device.poll(poll_type).unwrap(), expected);
        assert_eq!(
            *events.lock().unwrap(),
            vec![("lost", true), ("mapped", true), ("work_done", true)]
        );
    }
}
