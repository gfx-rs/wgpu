//! Tests of [`wgpu::Backend::Noop`].

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;

#[test]
fn device_is_not_available_by_default() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });

    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .expect_err("noop backend adapter present when it should not be");
}

#[test]
fn device_is_available_when_requested() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions::enabled(),
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });

    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .expect("noop backend adapter absent when it should be");
}

#[test]
fn device_and_buffers() {
    let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());

    // Demonstrate that creating and *writing* to a buffer succeeds.
    // This also involves creation of a staging buffer.
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hello world"),
        size: 8,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    assert_eq!(buffer.size(), 8);
    queue.write_buffer(&buffer, 0, &[1, 2, 3, 4]);
    queue.write_buffer(&buffer, 4, &[5, 6, 7, 8]);

    // Demonstrate that we can read back data from the buffer.
    // This also involves copy_buffer_to_buffer().
    let done: Arc<AtomicBool> = Arc::default();
    let done2 = done.clone();
    wgpu::util::DownloadBuffer::read_buffer(&device, &queue, &buffer.slice(..), move |result| {
        assert_eq!(*result.unwrap(), [1, 2, 3, 4, 5, 6, 7, 8],);
        done.store(true, Relaxed);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert!(done2.load(Relaxed));
}

#[test]
fn write_buffer_with_readback() {
    let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
    let data = [1, 2, 3, 4];
    let size = wgpu::BufferSize::new(data.len() as u64).unwrap();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: size.get(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut view = queue.write_buffer_with(&buffer, 0, size).unwrap();
    view.copy_from_slice(&data);
    drop(view);
    queue.submit([]);

    buffer.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    assert_eq!(*buffer.get_mapped_range(..).unwrap(), data);
}

/// Validated indirect draws do not panic on noop.
#[test]
fn draw_indirect_with_indirect_validation() {
    let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "@vertex fn vs() -> @builtin(position) vec4f { return vec4f(); }
             @fragment fn fs() -> @location(0) vec4f { return vec4f(); }"
                .into(),
        ),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: None,
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: None,
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&Default::default());
    let indirect = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::INDIRECT,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: Default::default(),
            })],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.draw_indirect(&indirect, 0);
    }
    queue.submit([encoder.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

/// Identically configured devices and their resources should be considered distinct,
/// even though they aren't actually distinct connections to any outside resources.
///
/// Noop resources are at risk that real resources are not because they have no state.
/// This used to fail but was fixed by architectural changes, and so this is a regression test.
#[test]
fn devices_and_resources_are_distinct() {
    let (device1, queue1) = dbg!(wgpu::Device::noop(&wgpu::DeviceDescriptor::default()));
    let (device2, queue2) = dbg!(wgpu::Device::noop(&wgpu::DeviceDescriptor::default()));
    assert_ne!(device1, device2);
    assert_ne!(queue1, queue2);

    let command_encoder1 =
        device1.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let command_encoder2 =
        device2.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    assert_ne!(command_encoder1, command_encoder2);

    // CommandBuffers don't implement PartialEq
    // let command_buffer1 = command_encoder1.finish();
    // let command_buffer2 = command_encoder2.finish();
    // assert_ne!(command_buffer1, command_buffer2);

    // Buffers are backed by real memory, so this is unlikely to fail, but test it anyway.
    let buffer_descriptor = wgpu::BufferDescriptor {
        label: None,
        size: 0,
        usage: wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    };
    let buffer1_1 = device1.create_buffer(&buffer_descriptor);
    let buffer1_2 = device1.create_buffer(&buffer_descriptor);
    let buffer2 = device2.create_buffer(&buffer_descriptor);
    assert_ne!(buffer1_1, buffer1_2);
    assert_ne!(buffer1_1, buffer2);

    let texture_descriptor = wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d::default(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };
    let texture1_1 = device1.create_texture(&texture_descriptor);
    let texture1_2 = device1.create_texture(&texture_descriptor);
    let texture2 = device2.create_texture(&texture_descriptor);
    assert_ne!(texture1_1, texture1_2);
    assert_ne!(texture1_1, texture2);

    let texture_view1_1 = texture1_1.create_view(&wgpu::TextureViewDescriptor::default());
    let texture_view1_2 = texture1_1.create_view(&wgpu::TextureViewDescriptor::default());
    let texture_view2 = texture2.create_view(&wgpu::TextureViewDescriptor::default());
    assert_ne!(texture_view1_1, texture_view1_2);
    assert_ne!(texture_view1_1, texture_view2);

    let sampler1_1 = device1.create_sampler(&wgpu::SamplerDescriptor::default());
    let sampler1_2 = device1.create_sampler(&wgpu::SamplerDescriptor::default());
    let sampler2 = device2.create_sampler(&wgpu::SamplerDescriptor::default());
    assert_ne!(sampler1_1, sampler1_2);
    assert_ne!(sampler1_1, sampler2);

    let query_set_descriptor = wgpu::QuerySetDescriptor {
        label: None,
        ty: wgpu::QueryType::Occlusion,
        count: 1,
    };
    let query_set1_1 = device1.create_query_set(&query_set_descriptor);
    let query_set1_2 = device1.create_query_set(&query_set_descriptor);
    let query_set2 = device2.create_query_set(&query_set_descriptor);
    assert_ne!(query_set1_1, query_set1_2);
    assert_ne!(query_set1_1, query_set2);

    let bind_group_layout_descriptor = &wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    };
    let bind_group_layout1_1 = device1.create_bind_group_layout(bind_group_layout_descriptor);
    let bind_group_layout1_2 = device1.create_bind_group_layout(bind_group_layout_descriptor);
    let bind_group_layout2 = device2.create_bind_group_layout(bind_group_layout_descriptor);
    assert_eq!(bind_group_layout1_1, bind_group_layout1_2); // OK to be equal
    assert_ne!(bind_group_layout1_1, bind_group_layout2);

    let bind_group1_1 = device1.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bind_group_layout1_1,
        entries: &[],
    });
    let bind_group1_2 = device1.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bind_group_layout1_2,
        entries: &[],
    });
    let bind_group2 = device2.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bind_group_layout2,
        entries: &[],
    });
    assert_ne!(bind_group1_1, bind_group1_2);
    assert_ne!(bind_group1_1, bind_group2);

    let pipeline_layout_descriptor = wgpu::PipelineLayoutDescriptor::default();
    let pipeline_layout1_1 = device1.create_pipeline_layout(&pipeline_layout_descriptor);
    let pipeline_layout1_2 = device1.create_pipeline_layout(&pipeline_layout_descriptor);
    let pipeline_layout2 = device2.create_pipeline_layout(&pipeline_layout_descriptor);
    assert_ne!(pipeline_layout1_1, pipeline_layout1_2);
    assert_ne!(pipeline_layout1_1, pipeline_layout2);

    let shader_module_descriptor = wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl("".into()),
    };
    let shader_module1_1 = device1.create_shader_module(shader_module_descriptor.clone());
    let shader_module1_2 = device1.create_shader_module(shader_module_descriptor.clone());
    let shader_module2 = device2.create_shader_module(shader_module_descriptor);
    assert_ne!(shader_module1_1, shader_module2);
    assert_ne!(shader_module1_1, shader_module1_2);

    // Not bothering to check pipelines.
}

/// `Instance::from_hal` keeps the flags the HAL instance was created with.
#[test]
fn from_hal_keeps_instance_flags() {
    use wgpu_hal::Instance as _;

    for strict in [false, true] {
        let mut flags = wgpu::InstanceFlags::empty();
        flags.set(wgpu::InstanceFlags::STRICT_WEBGPU_COMPLIANCE, strict);
        // SAFETY: The noop backend has no external state.
        let instance = unsafe {
            let hal = <wgpu_hal::api::Noop as wgpu_hal::Api>::Instance::init(
                &wgpu_hal::InstanceDescriptor {
                    name: "noop",
                    flags,
                    memory_budget_thresholds: Default::default(),
                    backend_options: wgpu::BackendOptions {
                        noop: wgpu::NoopBackendOptions::enabled(),
                        ..Default::default()
                    },
                    telemetry: None,
                    display: None,
                },
            )
            .unwrap();
            wgpu::Instance::from_hal::<wgpu_hal::api::Noop>(hal)
        };
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());

        // `DontCare` is only rejected under strict WebGPU compliance.
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    // SAFETY: The attachment's contents are never read.
                    load: wgpu::LoadOp::DontCare(unsafe { wgpu::LoadOpDontCare::enabled() }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        encoder.finish();
        let error = pollster::block_on(scope.pop());
        assert_eq!(error.is_some(), strict, "strict = {strict}: {error:?}");
    }
}
