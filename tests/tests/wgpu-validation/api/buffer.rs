//! Tests of [`wgpu::Buffer`] and related.

use wgpu::{
    hal::{api::Noop, Instance as _},
    BufferUsages, DownlevelFlags,
};
use wgpu_test::{fail, valid};

/// Ensures that submitting a command buffer referencing an already destroyed buffer
/// results in an error.
#[test]
#[should_panic = "Buffer with '' label has been destroyed"]
fn destroyed_buffer() {
    let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 1024,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    encoder.clear_buffer(&buffer, 0, None);

    buffer.destroy();

    queue.submit([encoder.finish()]);
}

#[test]
fn index_buffer_usage_requires_unrestricted_index_buffer() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions::enabled(),
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });

    // SAFETY: The instance is alive, and noop adapter enumeration needs no surface.
    let mut hal_adapter = unsafe {
        instance
            .as_hal::<Noop>()
            .unwrap()
            .enumerate_adapters(None, None)
            .pop()
            .unwrap()
    };
    hal_adapter
        .capabilities
        .downlevel
        .flags
        .remove(DownlevelFlags::UNRESTRICTED_INDEX_BUFFER);
    // SAFETY: The adapter came from this instance and reports fewer capabilities.
    let adapter = unsafe { instance.create_adapter_from_hal(hal_adapter) };
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();

    let create_buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: BufferUsages::INDEX | usage,
            mapped_at_creation: false,
        })
    };
    valid(&device, || {
        create_buffer(BufferUsages::COPY_SRC | BufferUsages::COPY_DST)
    });

    for usage in [
        BufferUsages::VERTEX,
        BufferUsages::UNIFORM,
        BufferUsages::INDIRECT,
        BufferUsages::STORAGE,
    ] {
        fail(
            &device,
            || create_buffer(usage),
            Some("UNRESTRICTED_INDEX_BUFFER"),
        );
    }
}
