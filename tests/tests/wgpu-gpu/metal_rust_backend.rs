use wgpu::{Backends, BufferUsages};
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
};

fn metal4_available(queue: &wgpu::Queue) -> bool {
    // SAFETY: the guard is only used to query the queue's initialized capabilities.
    let hal = unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
    let supported = hal.metal4_supported();
    assert_eq!(
        hal.metal4_available(),
        supported,
        "Metal 4 queue initialization mismatch"
    );
    if !supported {
        assert_eq!(hal.metal4_transfer_submissions(), 0);
        assert_eq!(hal.metal4_compute_submissions(), 0);
        assert_eq!(hal.metal4_render_submissions(), 0);
    }
    supported
}

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.push(METAL_RUST_BACKEND);
    tests.push(METAL_RUST_LOGICAL_DEVICE_IDENTITY);
    tests.push(METAL_RUST_RENDER_BIND_GROUP_INTEROP);
    tests.push(METAL_RUST_SHARED_BUFFER);
    tests.push(METAL_RUST_SHARED_TEXTURE_VIEW);
    tests.push(METAL_RUST_EVENT_HANDOFF);
    tests.push(METAL_RUST_GPU_ROUNDTRIP);
    tests.push(METAL_RUST_TEXTURE_ROUNDTRIP);
    tests.push(METAL_RUST_WGPU_COMPUTE);
    tests.push(METAL_RUST_WGPU_COMPUTE_RUNTIME_LENGTH);
    tests.push(METAL_RUST_WGPU_SAMPLED_TEXTURE);
    tests.push(METAL_RUST_WGPU_RENDER);
    tests.push(METAL_RUST_MIXED_TRANSFER_ORDER);
    tests.push(METAL_RUST_RAW_TRANSFER_FLUSH);
    tests.push(METAL_RUST_HAL_TRANSFERS_ON_METAL4);
    tests.push(METAL_RUST_QUEUE_USES_METAL4_TRANSFER);
    tests.push(METAL_RUST_QUEUE_MIXED_SUBMISSION_ORDER);
    tests.push(METAL_RUST_QUEUE_TEXTURE_COPY);
    tests.push(METAL_RUST_QUEUE_BUFFER_TEXTURE_COPY);
    tests.push(METAL_RUST_QUEUE_COMPUTE);
    tests.push(METAL_RUST_QUEUE_COMPUTE_THREADS);
    tests.push(METAL_RUST_QUEUE_RENDER);
    tests.push(METAL_RUST_QUEUE_RENDER_MSAA_RESOLVE);
    tests.push(METAL_RUST_QUEUE_RENDER_MSAA_STORE_LOAD);
    tests.push(METAL_RUST_QUEUE_RENDER_MSAA_STORE_THEN_RESOLVE);
    tests.push(METAL_RUST_QUEUE_RENDER_MRT);
    tests.push(METAL_RUST_QUEUE_RENDER_BINDINGS);
    tests.push(METAL_RUST_QUEUE_RENDER_COLOR_LOAD);
    tests.push(METAL_RUST_QUEUE_RENDER_BATCH);
    tests.push(METAL_RUST_QUEUE_RENDER_RUNTIME_LENGTH);
    tests.push(METAL_RUST_QUEUE_RENDER_RUNTIME_VERTEX_LENGTH);
    tests.push(METAL_RUST_QUEUE_RENDER_TEXTURE_BINDINGS);
    tests.push(METAL_RUST_QUEUE_RENDER_DEPTH);
    tests.push(METAL_RUST_QUEUE_RENDER_DEPTH_ONLY);
    tests.push(METAL_RUST_QUEUE_RENDER_STENCIL);
    tests.push(METAL_RUST_QUEUE_RENDER_BLEND_CONSTANTS);
    tests.push(METAL_RUST_QUEUE_RENDER_INDIRECT);
    tests.push(METAL_RUST_QUEUE_RENDER_MULTI_INDIRECT);
    tests.push(METAL_RUST_QUEUE_RENDER_ATTACHMENT_SUBRESOURCES);
    tests.push(METAL_RUST_QUEUE_RENDER_MSAA_DEPTH);
    tests.push(METAL_RUST_QUEUE_RENDER_MSAA_DEPTH_LOAD);
    tests.push(METAL_RUST_QUEUE_RENDER_DEPTH_LOAD);
    tests.push(METAL_RUST_QUEUE_RENDER_VERTEX);
    tests.push(METAL_RUST_QUEUE_RENDER_INDEXED);
    tests.push(METAL_RUST_QUEUE_COMPUTE_RUNTIME);
    tests.push(METAL_RUST_QUEUE_COMPUTE_MULTIPLE);
    tests.push(METAL_RUST_QUEUE_COMPUTE_REBIND);
    tests.push(METAL_RUST_QUEUE_COMPUTE_PIPELINE_SWITCH);
    tests.push(METAL_RUST_QUEUE_COMPUTE_INDIRECT);
    tests.push(METAL_RUST_QUEUE_COMPUTE_INDIRECT_RESTORE);
    tests.push(METAL_RUST_QUEUE_COMPUTE_FOLLOWED_BY_COPY);
}

#[apply(gpu_test!)]
static METAL_RUST_RENDER_BIND_GROUP_INTEROP: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        use wgpu::hal::metal::MetalRustBindGroupResource as R;
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 512,
            usage: BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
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
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        let sampler = ctx.device.create_sampler(&Default::default());
        let layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(256),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        {
            let hal_device = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let hal_group = unsafe { group.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let vs = unsafe {
                hal_device.metal_rust_render_bindings(&hal_group, wgpu::naga::ShaderStage::Vertex)
            }
            .unwrap();
            let fs = unsafe {
                hal_device.metal_rust_render_bindings(&hal_group, wgpu::naga::ShaderStage::Fragment)
            }
            .unwrap();
            assert!(matches!(
                vs.as_slice(),
                [R::Buffer {
                    binding: 3,
                    offset: 0,
                    dynamic_index: Some(0),
                    ..
                }]
            ));
            assert!(matches!(
                fs.as_slice(),
                [
                    R::Buffer { binding: 3, .. },
                    R::Texture { binding: 5, .. },
                    R::Sampler { binding: 7, .. }
                ]
            ));
        }
        buffer.destroy();
        assert!(unsafe { group.as_hal::<wgpu::hal::api::Metal>() }.is_none());
    });

#[apply(gpu_test!)]
static METAL_RUST_LOGICAL_DEVICE_IDENTITY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let (other, other_queue) = ctx.adapter.request_device(&Default::default()).await.unwrap();
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::COPY_DST, mapped_at_creation: false });
        let layout = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[] });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &[] });
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@compute @workgroup_size(1) fn cs() {} @vertex fn vs() -> @builtin(position) vec4<f32> { return vec4(0.0); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0); }".into()) });
        let compute = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("cs"), compilation_options: Default::default(), cache: None });
        let render = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        assert!(ctx.queue.belongs_to_device(&ctx.device) && !ctx.queue.belongs_to_device(&other));
        assert!(other_queue.belongs_to_device(&other) && !other_queue.belongs_to_device(&ctx.device));
        assert!(buffer.belongs_to_device(&ctx.device) && !buffer.belongs_to_device(&other));
        assert!(group.belongs_to_device(&ctx.device) && !group.belongs_to_device(&other));
        assert!(compute.belongs_to_device(&ctx.device) && !compute.belongs_to_device(&other));
        assert!(render.belongs_to_device(&ctx.device) && !render.belongs_to_device(&other));
        // Both logical devices use the same physical MTLDevice: logical identity
        // and native device identity must remain distinct concepts.
        let hal = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        let raw_buffer = unsafe { buffer.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        let raw_compute = unsafe { compute.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        assert!(hal.interop_owns_buffer(&raw_buffer));
        assert!(hal.interop_owns_compute_pipeline(&raw_compute));
    });

#[apply(gpu_test!)]
static METAL_RUST_BACKEND: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default().skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        assert_eq!(ctx.adapter_info.backend, wgpu::Backend::Metal);

        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("metal-rust backend smoke"),
            size: 16,
            usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&buffer, 0, None);
        ctx.queue.submit([encoder.finish()]);
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
    });

#[apply(gpu_test!)]
static METAL_RUST_SHARED_BUFFER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default().skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        let source = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal-Rust shared source"),
            size: 4,
            usage: BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        source
            .slice(..)
            .get_mapped_range_mut()
            .unwrap()
            .copy_from_slice(&0x12345678_u32.to_ne_bytes());
        source.unmap();
        {
            // SAFETY: both handles belong to this live device; this buffer is not
            // in use by the GPU and remains alive until the later copy completes.
            let hal_device = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let hal_buffer = unsafe { source.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let imported = unsafe { hal_device.metal_rust_buffer(&hal_buffer) }.unwrap();
            assert_eq!(imported.read(0, 4).unwrap(), 0x12345678_u32.to_ne_bytes());
            imported.write(0, &0xaabbccdd_u32.to_ne_bytes()).unwrap();
        }
        let target = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal-Rust shared readback"),
            size: 4,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&source, 0, &target, 0, 4);
        ctx.queue.submit([encoder.finish()]);
        target
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        assert_eq!(
            &*target.slice(..).get_mapped_range().unwrap(),
            &0xaabbccdd_u32.to_ne_bytes()
        );
        target.unmap();
    });

#[apply(gpu_test!)]
static METAL_RUST_SHARED_TEXTURE_VIEW: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default().skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Metal-Rust shared texture"),
            size: wgpu::Extent3d {
                width: 8,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        // SAFETY: the view and device are live and no GPU commands access the texture.
        let hal_device = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        let hal_view = unsafe { view.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        let imported = unsafe { hal_device.metal_rust_texture_view(&hal_view) }.unwrap();
        assert_eq!(imported.width(), 8);
        assert_eq!(imported.height(), 4);
    });

#[apply(gpu_test!)]
static METAL_RUST_EVENT_HANDOFF: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default().skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        let target = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("event gated target"),
            size: 4,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        {
            let native = {
                // SAFETY: the guard only imports the live device.
                let hal = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
                hal.metal_rust_device()
            };
            let event = native.new_shared_event().unwrap();
            let native_event = event.as_event();
            let producer = event.into_ffi();
            let ffi_event = producer.clone();
            let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }
                .unwrap()
                .metal4_transfer_submissions();
            {
                // SAFETY: this isolated test serializes submissions on its own queue.
                let queue = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
                queue.enable_strict_event_sync().unwrap();
            }
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&target, 0, None);
            let consumer = encoder.finish();
            ctx.queue.submit([]);
            let rollback_event = ffi_event.clone();
            let other_queue = ctx.queue.clone();
            let (start_tx, start_rx) = std::sync::mpsc::channel();
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            let concurrent = std::thread::spawn(move || {
                start_rx.recv().unwrap();
                other_queue.submit([]);
                let _ = done_tx.send(());
            });
            // SAFETY: both events belong to this device; preparation and rollback
            // are scoped to this submission while the core submission lock is held.
            let index = unsafe {
                ctx.queue.submit_with_hal_prepare(
                    [consumer],
                    Box::new(move |raw| {
                        start_tx.send(()).unwrap();
                        assert!(
                            done_rx
                                .recv_timeout(std::time::Duration::from_millis(50))
                                .is_err(),
                            "another submission bypassed the preparation lock"
                        );
                        let queue = raw
                            .as_any()
                            .downcast_ref::<wgpu::hal::metal::Queue>()
                            .unwrap();
                        queue.add_metal_rust_wait(&ffi_event, 1);
                    }),
                    Box::new(move |raw| {
                        let queue = raw
                            .as_any()
                            .downcast_ref::<wgpu::hal::metal::Queue>()
                            .unwrap();
                        queue.remove_wait_event(rollback_event.as_mtl_shared_event());
                    }),
                )
            };
            assert!(index.is_some());
            let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }
                .unwrap()
                .metal4_transfer_submissions();
            concurrent.join().unwrap();
            let completed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let observed = completed.clone();
            ctx.queue.on_submitted_work_done(move || {
                observed.store(true, std::sync::atomic::Ordering::Release)
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
            while std::time::Instant::now() < deadline {
                ctx.device.poll(wgpu::PollType::Poll).unwrap();
                std::thread::yield_now();
            }
            let completed_early = completed.load(std::sync::atomic::Ordering::Acquire);
            if metal4_available(&ctx.queue) {
                let queue = native.new_mtl4_command_queue().unwrap();
                queue.signal_event(&native_event, 1).unwrap();
            } else {
                producer.set_signaled_value(1).unwrap();
            }
            assert!(
                !metal4_available(&ctx.queue) || after > before,
                "event-gated submission did not use Metal 4"
            );
            assert!(
                !completed_early,
                "wgpu consumer completed before native event"
            );
        }
        target
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        assert_eq!(
            &*target.slice(..).get_mapped_range().unwrap(),
            &[0, 0, 0, 0]
        );
        target.unmap();
    });

#[apply(gpu_test!)]
static METAL_RUST_GPU_ROUNDTRIP: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default().skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        if !metal4_available(&ctx.queue) {
            eprintln!("Skipping direct Metal 4 encoding: native queue unavailable");
            return;
        }
        use metal_rust::metal::{ResidencyAllocation, ResidencySetDescriptor};
        let input = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal 4 input"),
            size: 4,
            usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal 4 output"),
            size: 4,
            usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal 4 roundtrip readback"),
            size: 4,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        {
            // SAFETY: this test keeps both wgpu resources alive through completion
            // and orders their GPU accesses with submission-scoped events.
            let hal = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let native = hal.metal_rust_device();
            let native_input =
                unsafe { hal.metal_rust_buffer(&input.as_hal::<wgpu::hal::api::Metal>().unwrap()) }
                    .unwrap();
            let native_output = unsafe {
                hal.metal_rust_buffer(&output.as_hal::<wgpu::hal::api::Metal>().unwrap())
            }
            .unwrap();
            drop(hal);
            let producer = native.new_shared_event().unwrap();
            let producer_native = producer.as_event();
            let producer_ffi = producer.into_ffi();
            let producer_rollback = producer_ffi.clone();
            let consumer = native.new_shared_event().unwrap();
            let consumer_native = consumer.as_event();
            // SAFETY: the consumer event and both queues belong to this device.
            let consumer_wait =
                unsafe { wgpu::hal::metal::ExternalSharedEvent::from_metal_rust(&consumer) };
            let consumer_rollback = consumer_wait.clone();
            let native_queue = native.new_mtl4_command_queue().unwrap();
            let allocator = native.new_mtl4_command_allocator().unwrap();
            let residency = native
                .new_residency_set(&ResidencySetDescriptor::new().unwrap())
                .unwrap();
            residency
                .add_allocations(&[
                    ResidencyAllocation::Buffer(&native_input),
                    ResidencyAllocation::Buffer(&native_output),
                ])
                .unwrap();
            residency.commit().unwrap();
            native_queue.add_residency_set(&residency).unwrap();
            {
                // SAFETY: strict mode is enabled before recording the wgpu consumer.
                let hal_queue = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
                hal_queue.enable_strict_event_sync().unwrap();
            }
            ctx.queue
                .write_buffer(&input, 0, &0x12345678_u32.to_ne_bytes());
            let mut initialize = ctx.device.create_command_encoder(&Default::default());
            initialize.clear_buffer(&output, 0, None);
            // SAFETY: callbacks execute under the queue submission lock.
            unsafe {
                ctx.queue.submit_with_hal_prepare(
                    [initialize.finish()],
                    Box::new(move |raw| {
                        raw.as_any()
                            .downcast_ref::<wgpu::hal::metal::Queue>()
                            .unwrap()
                            .add_metal_rust_signal(&producer_ffi, 1)
                    }),
                    Box::new(move |raw| {
                        raw.as_any()
                            .downcast_ref::<wgpu::hal::metal::Queue>()
                            .unwrap()
                            .remove_signal_event(producer_rollback.as_mtl_shared_event());
                    }),
                )
            }
            .unwrap();
            native_queue.wait_for_event(&producer_native, 1).unwrap();
            let mut command = native
                .new_mtl4_command_buffer()
                .unwrap()
                .begin(&allocator, None)
                .unwrap();
            let copy = command.compute_encoder().unwrap();
            copy.copy_buffer(&native_input, 0..4, &native_output, 0)
                .unwrap();
            copy.end().unwrap();
            let submitted = native_queue
                .submit(vec![command.end().unwrap()], None)
                .unwrap();
            native_queue.signal_event(&consumer_native, 1).unwrap();
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 4);
            // SAFETY: callbacks execute under the queue submission lock and share the device.
            unsafe {
                ctx.queue.submit_with_hal_prepare(
                    [encoder.finish()],
                    Box::new(move |raw| {
                        consumer_wait.stage_wait(
                            raw.as_any()
                                .downcast_ref::<wgpu::hal::metal::Queue>()
                                .unwrap(),
                            1,
                        )
                    }),
                    Box::new(move |raw| {
                        consumer_rollback.remove_wait(
                            raw.as_any()
                                .downcast_ref::<wgpu::hal::metal::Queue>()
                                .unwrap(),
                        );
                    }),
                )
            }
            .unwrap();
            submitted.wait().unwrap();
        }
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        assert_eq!(
            &*readback.slice(..).get_mapped_range().unwrap(),
            &0x12345678_u32.to_ne_bytes()
        );
        readback.unmap();
    });

#[apply(gpu_test!)]
static METAL_RUST_TEXTURE_ROUNDTRIP: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default().skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        if !metal4_available(&ctx.queue) {
            eprintln!("Skipping direct Metal 4 encoding: native queue unavailable");
            return;
        }
        use metal_rust::metal::{ResidencyAllocation, ResidencySetDescriptor};
        let make_texture = || {
            ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Metal 4 shared texture"),
                size: wgpu::Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let input = make_texture();
        let output = make_texture();
        let input_view = input.create_view(&Default::default());
        let output_view = output.create_view(&Default::default());
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("texture readback"),
            size: 1024,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        {
            // SAFETY: owners remain live and all accesses are ordered by events.
            let hal = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let native = hal.metal_rust_device();
            let source = unsafe {
                hal.metal_rust_texture_view(&input_view.as_hal::<wgpu::hal::api::Metal>().unwrap())
            }
            .unwrap();
            let destination = unsafe {
                hal.metal_rust_texture_view(&output_view.as_hal::<wgpu::hal::api::Metal>().unwrap())
            }
            .unwrap();
            drop(hal);
            let producer = native.new_shared_event().unwrap();
            let producer_native = producer.as_event();
            let producer_ffi = producer.into_ffi();
            let producer_rollback = producer_ffi.clone();
            let consumer = native.new_shared_event().unwrap();
            let consumer_native = consumer.as_event();
            let consumer_ffi = consumer.into_ffi();
            let consumer_rollback = consumer_ffi.clone();
            let native_queue = native.new_mtl4_command_queue().unwrap();
            let allocator = native.new_mtl4_command_allocator().unwrap();
            let residency = native
                .new_residency_set(&ResidencySetDescriptor::new().unwrap())
                .unwrap();
            residency
                .add_allocations(&[
                    ResidencyAllocation::Texture(&source),
                    ResidencyAllocation::Texture(&destination),
                ])
                .unwrap();
            residency.commit().unwrap();
            native_queue.add_residency_set(&residency).unwrap();
            {
                // SAFETY: strict gating is enabled before recording consumers.
                let queue = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
                queue.enable_strict_event_sync().unwrap();
            }
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            for (view, color) in [
                (
                    &input_view,
                    wgpu::Color {
                        r: 1.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    },
                ),
                (&output_view, wgpu::Color::BLACK),
            ] {
                let attachments = [Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(color),
                        store: wgpu::StoreOp::Store,
                    },
                })];
                drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &attachments,
                    ..Default::default()
                }));
            }
            // SAFETY: both queues belong to this device; callbacks run under the submission lock.
            unsafe {
                ctx.queue.submit_with_hal_prepare(
                    [encoder.finish()],
                    Box::new(move |raw| {
                        raw.as_any()
                            .downcast_ref::<wgpu::hal::metal::Queue>()
                            .unwrap()
                            .add_metal_rust_signal(&producer_ffi, 1)
                    }),
                    Box::new(move |raw| {
                        raw.as_any()
                            .downcast_ref::<wgpu::hal::metal::Queue>()
                            .unwrap()
                            .remove_signal_event(producer_rollback.as_mtl_shared_event());
                    }),
                )
            }
            .unwrap();
            native_queue.wait_for_event(&producer_native, 1).unwrap();
            let mut command = native
                .new_mtl4_command_buffer()
                .unwrap()
                .begin(&allocator, None)
                .unwrap();
            let copy = command.compute_encoder().unwrap();
            copy.copy_texture(&source, &destination).unwrap();
            copy.end().unwrap();
            let pending = native_queue
                .submit(vec![command.end().unwrap()], None)
                .unwrap();
            native_queue.signal_event(&consumer_native, 1).unwrap();
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &output,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(4),
                    },
                },
                wgpu::Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
            );
            // SAFETY: the native signal gates this exact wgpu consumer.
            unsafe {
                ctx.queue.submit_with_hal_prepare(
                    [encoder.finish()],
                    Box::new(move |raw| {
                        raw.as_any()
                            .downcast_ref::<wgpu::hal::metal::Queue>()
                            .unwrap()
                            .add_metal_rust_wait(&consumer_ffi, 1)
                    }),
                    Box::new(move |raw| {
                        raw.as_any()
                            .downcast_ref::<wgpu::hal::metal::Queue>()
                            .unwrap()
                            .remove_wait_event(consumer_rollback.as_mtl_shared_event());
                    }),
                )
            }
            .unwrap();
            pending.wait().unwrap();
        }
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        let pixels = readback.slice(..).get_mapped_range().unwrap();
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(
                    &pixels[y * 256 + x * 4..y * 256 + x * 4 + 4],
                    &[255, 0, 0, 255]
                );
            }
        }
        drop(pixels);
        readback.unmap();
    });

#[apply(gpu_test!)]
static METAL_RUST_WGPU_COMPUTE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        if !metal4_available(&ctx.queue) {
            eprintln!("Skipping direct Metal 4 encoding: native queue unavailable");
            return;
        }
        use metal_rust::metal::{ResidencyAllocation, ResidencySetDescriptor, Size};
        use metal_rust::metal4::ArgumentTableDescriptor;
        let input = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_DST, mapped_at_creation: false });
        let output = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read> input: array<u32, 1>; @group(0) @binding(1) var<storage, read_write> output: array<u32, 1>; @compute @workgroup_size(1) fn main() { output[0] = input[0] + 1u; }".into()) });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        {
            // SAFETY: the wgpu owners stay live, compatible slots are used, and GPU accesses are event-ordered.
            let hal = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let raw_pipeline = unsafe { pipeline.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let native = hal.metal_rust_device();
            let native_pipeline = unsafe { hal.metal_rust_compute_pipeline(&raw_pipeline) }.unwrap();
            let input_slot = raw_pipeline.interop_buffer_slot(0, 0).unwrap();
            let output_slot = raw_pipeline.interop_buffer_slot(0, 1).unwrap();
            assert!(raw_pipeline.interop_buffer_sizes().is_none_or(|(_, sizes)| sizes.is_empty()));
            let wg = raw_pipeline.interop_workgroup_size();
            assert!(raw_pipeline.interop_threadgroup_memory_sizes().is_empty());
            let source = unsafe { hal.metal_rust_buffer(&input.as_hal::<wgpu::hal::api::Metal>().unwrap()) }.unwrap();
            let destination = unsafe { hal.metal_rust_buffer(&output.as_hal::<wgpu::hal::api::Metal>().unwrap()) }.unwrap();
            drop(raw_pipeline); drop(hal);
            let temporary = native.new_buffer(4, metal_rust::ResourceOptions::SHARED).unwrap();
            let mut table_desc = ArgumentTableDescriptor::new();
            table_desc.set_max_buffer_bind_count((input_slot.max(output_slot) + 1) as usize).unwrap();
            let table = native.new_mtl4_argument_table(&table_desc).unwrap();
            table.set_buffer(&temporary, 0, input_slot as usize).unwrap();
            table.set_buffer(&destination, 0, output_slot as usize).unwrap();
            let residency = native.new_residency_set(&ResidencySetDescriptor::new().unwrap()).unwrap();
            residency.add_allocations(&[ResidencyAllocation::Buffer(&source), ResidencyAllocation::Buffer(&destination), ResidencyAllocation::Buffer(&temporary)]).unwrap(); residency.commit().unwrap();
            let native_queue = native.new_mtl4_command_queue().unwrap(); native_queue.add_residency_set(&residency).unwrap();
            let allocator = native.new_mtl4_command_allocator().unwrap();
            let consumer = native.new_shared_event().unwrap(); let consumer_native = consumer.as_event(); let consumer_ffi = consumer.into_ffi(); let consumer_rollback = consumer_ffi.clone();
            { let queue = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap(); queue.enable_strict_event_sync().unwrap(); }
            ctx.queue.write_buffer(&input, 0, &41_u32.to_ne_bytes());
            let mut init = ctx.device.create_command_encoder(&Default::default()); init.clear_buffer(&output, 0, None);
            let producer_index = ctx.queue.submit([init.finish()]).unwrap();
            // SAFETY: the fence is borrowed without mutation and this index is from its queue.
            let producer_event = unsafe { ctx.device.submission_fence_as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal_rust_shared_event().unwrap();
            ctx.queue.submit([]);
            native_queue.wait_for_event(&producer_event.as_event(), producer_index.hal_fence_value()).unwrap();
            let mut command = native.new_mtl4_command_buffer().unwrap().begin(&allocator, None).unwrap();
            let copy = command.compute_encoder().unwrap(); copy.copy_buffer(&source, 0..4, &temporary, 0).unwrap(); copy.end().unwrap();
            let barrier = wgpu::hal::metal::metal4_sync::buffer_transition(wgpu::BufferUses::COPY_DST, wgpu::BufferUses::STORAGE_READ_ONLY).consumer_barrier(metal_rust::metal::Stages::StageDispatch).unwrap().unwrap();
            let compute = command.compute_encoder().unwrap();
            compute.barrier_after_queue_stages(barrier.after, barrier.before, barrier.visibility).unwrap();
            compute.set_compute_pipeline_state(&native_pipeline).unwrap(); compute.set_argument_table(Some(&table)).unwrap();
            compute.dispatch_threadgroups(Size::new(1, 1, 1), Size::new(wg[0], wg[1], wg[2])).unwrap(); compute.end().unwrap();
            let submitted = native_queue.submit(vec![command.end().unwrap()], None).unwrap(); native_queue.signal_event(&consumer_native, 1).unwrap();
            let mut encoder = ctx.device.create_command_encoder(&Default::default()); encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 4);
            unsafe { ctx.queue.submit_with_hal_prepare([encoder.finish()],
                Box::new(move |raw| raw.as_any().downcast_ref::<wgpu::hal::metal::Queue>().unwrap().add_metal_rust_wait(&consumer_ffi, 1)),
                Box::new(move |raw| { raw.as_any().downcast_ref::<wgpu::hal::metal::Queue>().unwrap().remove_wait_event(consumer_rollback.as_mtl_shared_event()); })) }.unwrap();
            submitted.wait().unwrap();
        }
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(&*readback.slice(..).get_mapped_range().unwrap(), &42_u32.to_ne_bytes()); readback.unmap();
    });

#[apply(gpu_test!)]
static METAL_RUST_WGPU_COMPUTE_RUNTIME_LENGTH: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        if !metal4_available(&ctx.queue) {
            eprintln!("Skipping direct Metal 4 encoding: native queue unavailable");
            return;
        }
        use metal_rust::metal::{ResidencyAllocation, ResidencySetDescriptor, Size};
        use metal_rust::metal4::ArgumentTableDescriptor;
        let input = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_DST, mapped_at_creation: false });
        let output = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read> input: array<u32>; @group(0) @binding(1) var<storage, read_write> output: array<u32, 1>; @compute @workgroup_size(1) fn main() { output[0] = input[0] + arrayLength(&input); }".into()) });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        {
            // SAFETY: the wgpu owners stay live, compatible slots are used, and GPU accesses are event-ordered.
            let hal = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let raw_pipeline = unsafe { pipeline.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let native = hal.metal_rust_device();
            let native_pipeline = unsafe { hal.metal_rust_compute_pipeline(&raw_pipeline) }.unwrap();
            let input_slot = raw_pipeline.interop_buffer_slot(0, 0).unwrap();
            let output_slot = raw_pipeline.interop_buffer_slot(0, 1).unwrap();
            let (sizes_slot, size_words) = raw_pipeline.interop_build_buffer_sizes(&[((0, 0, 0), 4)]).expect("runtime-sized input requires a size table");
            assert!(size_words.contains(&4));
            let wg = raw_pipeline.interop_workgroup_size();
            assert!(raw_pipeline.interop_threadgroup_memory_sizes().is_empty());
            let source = unsafe { hal.metal_rust_buffer(&input.as_hal::<wgpu::hal::api::Metal>().unwrap()) }.unwrap();
            let destination = unsafe { hal.metal_rust_buffer(&output.as_hal::<wgpu::hal::api::Metal>().unwrap()) }.unwrap();
            drop(raw_pipeline); drop(hal);
            let temporary = native.new_buffer(4, metal_rust::ResourceOptions::SHARED).unwrap();
            let mut table_desc = ArgumentTableDescriptor::new();
            table_desc.set_max_buffer_bind_count((input_slot.max(output_slot).max(sizes_slot) + 1) as usize).unwrap();
            let table = native.new_mtl4_argument_table(&table_desc).unwrap();
            table.set_buffer(&temporary, 0, input_slot as usize).unwrap();
            table.set_buffer(&destination, 0, output_slot as usize).unwrap();
            let size_bytes: Vec<u8> = size_words.iter().flat_map(|word| word.to_ne_bytes()).collect();
            let size_buffer = native.new_buffer(size_bytes.len(), metal_rust::ResourceOptions::SHARED).unwrap();
            size_buffer.write(0, &size_bytes).unwrap();
            table.set_buffer(&size_buffer, 0, sizes_slot as usize).unwrap();
            let residency = native.new_residency_set(&ResidencySetDescriptor::new().unwrap()).unwrap();
            residency.add_allocations(&[ResidencyAllocation::Buffer(&source), ResidencyAllocation::Buffer(&destination), ResidencyAllocation::Buffer(&temporary), ResidencyAllocation::Buffer(&size_buffer)]).unwrap(); residency.commit().unwrap();
            let native_queue = native.new_mtl4_command_queue().unwrap(); native_queue.add_residency_set(&residency).unwrap();
            let allocator = native.new_mtl4_command_allocator().unwrap();
            let consumer = native.new_shared_event().unwrap(); let consumer_native = consumer.as_event(); let consumer_ffi = consumer.into_ffi(); let consumer_rollback = consumer_ffi.clone();
            { let queue = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap(); queue.enable_strict_event_sync().unwrap(); }
            ctx.queue.write_buffer(&input, 0, &41_u32.to_ne_bytes());
            let mut init = ctx.device.create_command_encoder(&Default::default()); init.clear_buffer(&output, 0, None);
            let producer_index = ctx.queue.submit([init.finish()]).unwrap();
            // SAFETY: the fence is borrowed without mutation and this index is from its queue.
            let producer_event = unsafe { ctx.device.submission_fence_as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal_rust_shared_event().unwrap();
            ctx.queue.submit([]);
            native_queue.wait_for_event(&producer_event.as_event(), producer_index.hal_fence_value()).unwrap();
            let mut command = native.new_mtl4_command_buffer().unwrap().begin(&allocator, None).unwrap();
            let copy = command.compute_encoder().unwrap(); copy.copy_buffer(&source, 0..4, &temporary, 0).unwrap(); copy.end().unwrap();
            let barrier = wgpu::hal::metal::metal4_sync::buffer_transition(wgpu::BufferUses::COPY_DST, wgpu::BufferUses::STORAGE_READ_ONLY).consumer_barrier(metal_rust::metal::Stages::StageDispatch).unwrap().unwrap();
            let compute = command.compute_encoder().unwrap();
            compute.barrier_after_queue_stages(barrier.after, barrier.before, barrier.visibility).unwrap();
            compute.set_compute_pipeline_state(&native_pipeline).unwrap(); compute.set_argument_table(Some(&table)).unwrap();
            compute.dispatch_threadgroups(Size::new(1, 1, 1), Size::new(wg[0], wg[1], wg[2])).unwrap(); compute.end().unwrap();
            let submitted = native_queue.submit(vec![command.end().unwrap()], None).unwrap(); native_queue.signal_event(&consumer_native, 1).unwrap();
            let mut encoder = ctx.device.create_command_encoder(&Default::default()); encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 4);
            unsafe { ctx.queue.submit_with_hal_prepare([encoder.finish()],
                Box::new(move |raw| raw.as_any().downcast_ref::<wgpu::hal::metal::Queue>().unwrap().add_metal_rust_wait(&consumer_ffi, 1)),
                Box::new(move |raw| { raw.as_any().downcast_ref::<wgpu::hal::metal::Queue>().unwrap().remove_wait_event(consumer_rollback.as_mtl_shared_event()); })) }.unwrap();
            submitted.wait().unwrap();
        }
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(&*readback.slice(..).get_mapped_range().unwrap(), &42_u32.to_ne_bytes()); readback.unmap();
    });

#[apply(gpu_test!)]
static METAL_RUST_WGPU_SAMPLED_TEXTURE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        if !metal4_available(&ctx.queue) {
            eprintln!("Skipping direct Metal 4 encoding: native queue unavailable");
            return;
        }
        use metal_rust::metal::{ResidencyAllocation, ResidencySetDescriptor, Size};
        use metal_rust::metal4::ArgumentTableDescriptor;
        let input = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_DST, mapped_at_creation: false });
        let output = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let image = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
        let image_view = image.create_view(&Default::default());
        let sampler = ctx.device.create_sampler(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read> input: array<u32, 1>; @group(0) @binding(1) var<storage, read_write> output: array<u32, 1>; @group(0) @binding(2) var image: texture_2d<f32>; @group(0) @binding(3) var smp: sampler; @compute @workgroup_size(1) fn main() { output[0] = input[0] + u32(textureSampleLevel(image, smp, vec2<f32>(0.5), 0.0).r * 255.0); }".into()) });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        {
            // SAFETY: the wgpu owners stay live, compatible slots are used, and GPU accesses are event-ordered.
            let hal = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let raw_pipeline = unsafe { pipeline.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let native = hal.metal_rust_device();
            let native_pipeline = unsafe { hal.metal_rust_compute_pipeline(&raw_pipeline) }.unwrap();
            let input_slot = raw_pipeline.interop_buffer_slot(0, 0).unwrap();
            let output_slot = raw_pipeline.interop_buffer_slot(0, 1).unwrap();
            assert!(raw_pipeline.interop_buffer_sizes().is_none_or(|(_, sizes)| sizes.is_empty()));
            let texture_slot = raw_pipeline.interop_binding(0, 2).unwrap().texture.unwrap();
            let sampler_slot = match raw_pipeline.interop_binding(0, 3).unwrap().sampler.as_ref().unwrap() { wgpu::naga::back::msl::BindSamplerTarget::Resource(slot) => *slot, _ => panic!("expected sampler resource") };
            let native_image = unsafe { hal.metal_rust_texture_view(&image_view.as_hal::<wgpu::hal::api::Metal>().unwrap()) }.unwrap();
            let native_sampler = unsafe { hal.metal_rust_sampler(&sampler.as_hal::<wgpu::hal::api::Metal>().unwrap()) }.unwrap();
            let wg = raw_pipeline.interop_workgroup_size();
            assert!(raw_pipeline.interop_threadgroup_memory_sizes().is_empty());
            let source = unsafe { hal.metal_rust_buffer(&input.as_hal::<wgpu::hal::api::Metal>().unwrap()) }.unwrap();
            let destination = unsafe { hal.metal_rust_buffer(&output.as_hal::<wgpu::hal::api::Metal>().unwrap()) }.unwrap();
            drop(raw_pipeline); drop(hal);
            let mut table_desc = ArgumentTableDescriptor::new();
            table_desc.set_max_buffer_bind_count((input_slot.max(output_slot) + 1) as usize).unwrap();
            table_desc.set_max_texture_bind_count(texture_slot as usize + 1).unwrap();
            table_desc.set_max_sampler_state_bind_count(sampler_slot as usize + 1).unwrap();
            let table = native.new_mtl4_argument_table(&table_desc).unwrap();
            table.set_texture(&native_image, texture_slot as usize).unwrap();
            table.set_sampler_state(&native_sampler, sampler_slot as usize).unwrap();
            table.set_buffer(&source, 0, input_slot as usize).unwrap();
            table.set_buffer(&destination, 0, output_slot as usize).unwrap();
            let residency = native.new_residency_set(&ResidencySetDescriptor::new().unwrap()).unwrap();
            residency.add_allocations(&[ResidencyAllocation::Buffer(&source), ResidencyAllocation::Buffer(&destination), ResidencyAllocation::Texture(&native_image)]).unwrap(); residency.commit().unwrap();
            let native_queue = native.new_mtl4_command_queue().unwrap(); native_queue.add_residency_set(&residency).unwrap();
            let allocator = native.new_mtl4_command_allocator().unwrap();
            let consumer = native.new_shared_event().unwrap(); let consumer_native = consumer.as_event(); let consumer_ffi = consumer.into_ffi(); let consumer_rollback = consumer_ffi.clone();
            { let queue = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap(); queue.enable_strict_event_sync().unwrap(); }
            ctx.queue.write_buffer(&input, 0, &41_u32.to_ne_bytes());
            let mut init = ctx.device.create_command_encoder(&Default::default()); init.clear_buffer(&output, 0, None);
            { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &image_view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::RED), store: wgpu::StoreOp::Store } })]; drop(init.begin_render_pass(&wgpu::RenderPassDescriptor { label: None, color_attachments: &attachments, ..Default::default() })); }
            let producer_index = ctx.queue.submit([init.finish()]).unwrap();
            // SAFETY: the fence is borrowed without mutation and this index is from its queue.
            let producer_event = unsafe { ctx.device.submission_fence_as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal_rust_shared_event().unwrap();
            ctx.queue.submit([]);
            native_queue.wait_for_event(&producer_event.as_event(), producer_index.hal_fence_value()).unwrap();
            let mut command = native.new_mtl4_command_buffer().unwrap().begin(&allocator, None).unwrap();
            let compute = command.compute_encoder().unwrap(); compute.set_compute_pipeline_state(&native_pipeline).unwrap(); compute.set_argument_table(Some(&table)).unwrap();
            compute.dispatch_threadgroups(Size::new(1, 1, 1), Size::new(wg[0], wg[1], wg[2])).unwrap(); compute.end().unwrap();
            let submitted = native_queue.submit(vec![command.end().unwrap()], None).unwrap(); native_queue.signal_event(&consumer_native, 1).unwrap();
            let mut encoder = ctx.device.create_command_encoder(&Default::default()); encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 4);
            unsafe { ctx.queue.submit_with_hal_prepare([encoder.finish()],
                Box::new(move |raw| raw.as_any().downcast_ref::<wgpu::hal::metal::Queue>().unwrap().add_metal_rust_wait(&consumer_ffi, 1)),
                Box::new(move |raw| { raw.as_any().downcast_ref::<wgpu::hal::metal::Queue>().unwrap().remove_wait_event(consumer_rollback.as_mtl_shared_event()); })) }.unwrap();
            submitted.wait().unwrap();
        }
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(&*readback.slice(..).get_mapped_range().unwrap(), &296_u32.to_ne_bytes()); readback.unmap();
    });

#[apply(gpu_test!)]
static METAL_RUST_WGPU_RENDER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        if !metal4_available(&ctx.queue) {
            eprintln!("Skipping direct Metal 4 encoding: native queue unavailable");
            return;
        }
        use metal_rust::metal::{ResidencyAllocation, ResidencySetDescriptor, ClearColor, RenderStages};
        use metal_rust::metal4::{RenderPassDescriptor, ArgumentTableDescriptor};
        for (depth_clear, expected) in [(0.25, [0, 0, 0, 255]), (0.75, [255, 0, 0, 255])] {
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let depth = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Depth32Float, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
        let depth_view = depth.create_view(&Default::default());
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let vertices = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 24, usage: BufferUsages::VERTEX, mapped_at_creation: true });
        { let mut bytes = Vec::new(); for value in [-1.0_f32, -1.0, 3.0, -1.0, -1.0, 3.0] { bytes.extend_from_slice(&value.to_ne_bytes()); } vertices.slice(..).get_mapped_range_mut().unwrap().copy_from_slice(&bytes); } vertices.unmap();
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@location(0) position: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4(position, 0.5, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0, 0.0, 0.0, 1.0); }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 }] })] }, primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() }, depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(), bias: Default::default() }), multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        {
            // SAFETY: pipeline and texture belong to this device, match the render pass,
            // and their owners remain live until the event-ordered work completes.
            let hal = unsafe { ctx.device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let native = hal.metal_rust_device();
            let raw_pipeline = unsafe { pipeline.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let slot = raw_pipeline.interop_vertex_buffer_slot(0).unwrap();
            let (size_slot, storage_sizes, vertex_slots) = raw_pipeline.interop_sizes(wgpu::naga::ShaderStage::Vertex).unwrap();
            assert!(storage_sizes.is_empty());
            assert_eq!(vertex_slots, vec![slot]);
            let native_pipeline = unsafe { hal.metal_rust_render_pipeline(&raw_pipeline) }.unwrap();
            let state = unsafe { hal.metal_rust_render_state(&raw_pipeline) }.unwrap();
            let native_vertices = unsafe { hal.metal_rust_buffer(&vertices.as_hal::<wgpu::hal::api::Metal>().unwrap()) }.unwrap();
            drop(raw_pipeline);
            let native_texture = unsafe { hal.metal_rust_texture_view(&view.as_hal::<wgpu::hal::api::Metal>().unwrap()) }.unwrap();
            let native_depth = unsafe { hal.metal_rust_texture_view(&depth_view.as_hal::<wgpu::hal::api::Metal>().unwrap()) }.unwrap();
            drop(hal);
            let native_queue = native.new_mtl4_command_queue().unwrap();
            let allocator = native.new_mtl4_command_allocator().unwrap();
            let residency = native.new_residency_set(&ResidencySetDescriptor::new().unwrap()).unwrap();
            residency.add_allocations(&[ResidencyAllocation::Texture(&native_texture), ResidencyAllocation::Texture(&native_depth), ResidencyAllocation::Buffer(&native_vertices)]).unwrap(); residency.commit().unwrap(); native_queue.add_residency_set(&residency).unwrap();
            let sizes = native.new_buffer(4, metal_rust::ResourceOptions::SHARED).unwrap(); sizes.write(0, &24_u32.to_ne_bytes()).unwrap();
            residency.add_allocations(&[ResidencyAllocation::Buffer(&sizes)]).unwrap(); residency.commit().unwrap();
            let mut table_desc = ArgumentTableDescriptor::new(); table_desc.set_max_buffer_bind_count(slot.max(size_slot) as usize + 1).unwrap();
            let table = native.new_mtl4_argument_table(&table_desc).unwrap(); table.set_buffer(&native_vertices, 0, slot as usize).unwrap(); table.set_buffer(&sizes, 0, size_slot as usize).unwrap();
            let pass = RenderPassDescriptor::new().unwrap(); pass.set_color_attachment(0, &native_texture, ClearColor::new(0.0, 0.0, 0.0, 1.0)).unwrap(); pass.set_depth32_attachment_load(&native_depth).unwrap();
            let completion = native.new_shared_event().unwrap(); let completion_native = completion.as_event(); let completion_ffi = completion.into_ffi(); let rollback = completion_ffi.clone();
            { let queue = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap(); queue.enable_strict_event_sync().unwrap(); }
            let mut initialize = ctx.device.create_command_encoder(&Default::default());
            { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; drop(initialize.begin_render_pass(&wgpu::RenderPassDescriptor { label: None, color_attachments: &attachments, depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(depth_clear), store: wgpu::StoreOp::Store }), stencil_ops: None }), ..Default::default() })); }
            let index = ctx.queue.submit([initialize.finish()]).unwrap();
            let event = unsafe { ctx.device.submission_fence_as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal_rust_shared_event().unwrap();
            native_queue.wait_for_event(&event.as_event(), index.hal_fence_value()).unwrap();
            let mut command = native.new_mtl4_command_buffer().unwrap().begin(&allocator, None).unwrap();
            let render = command.render_encoder(&pass, None).unwrap(); render.set_render_pipeline_state(&native_pipeline).unwrap(); render.set_cull_mode(state.cull_mode).unwrap(); render.set_front_facing_winding(state.front_winding).unwrap(); render.set_triangle_fill_mode(state.fill_mode).unwrap(); render.set_depth_stencil_state(state.depth_stencil.as_ref()).unwrap(); render.set_argument_table(Some(&table), RenderStages::RenderStageVertex).unwrap(); render.draw_primitives(metal_rust::PrimitiveType::Triangle, 0, 3).unwrap(); render.end().unwrap();
            let pending = native_queue.submit(vec![command.end().unwrap()], None).unwrap(); native_queue.signal_event(&completion_native, 1).unwrap();
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 });
            unsafe { ctx.queue.submit_with_hal_prepare([encoder.finish()], Box::new(move |raw| raw.as_any().downcast_ref::<wgpu::hal::metal::Queue>().unwrap().add_metal_rust_wait(&completion_ffi, 1)), Box::new(move |raw| { raw.as_any().downcast_ref::<wgpu::hal::metal::Queue>().unwrap().remove_wait_event(rollback.as_mtl_shared_event()); })) }.unwrap();
            pending.wait().unwrap();
        }
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let pixels = readback.slice(..).get_mapped_range().unwrap(); for y in 0..4 { for x in 0..4 { assert_eq!(&pixels[y*256+x*4..y*256+x*4+4], &expected); } } drop(pixels); readback.unmap();
        }
    });

#[apply(gpu_test!)]
static METAL_RUST_MIXED_TRANSFER_ORDER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&buffer, 0, &[42, 42, 42, 42]);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&buffer, 0, None);
        encoder.insert_debug_marker("transfer boundary");
        encoder.copy_buffer_to_buffer(&buffer, 0, &readback, 0, 4);
        ctx.queue.submit([encoder.finish()]).unwrap();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        assert_eq!(
            &*readback.slice(..).get_mapped_range().unwrap(),
            &[0, 0, 0, 0]
        );
        readback.unmap();
    });

#[apply(gpu_test!)]
static METAL_RUST_RAW_TRANSFER_FLUSH: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let raw_buffer = unsafe { buffer.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        // SAFETY: the raw buffer belongs to this encoder's device, and the range is valid.
        unsafe {
            encoder.as_hal_mut::<wgpu::hal::api::Metal, _, _>(|raw| {
                let raw = raw.unwrap();
                wgpu::hal::CommandEncoder::clear_buffer(raw, &raw_buffer, 0..4);
                assert!(raw.raw_command_buffer().is_none());
                assert!(raw.prepare_raw_command_buffer().is_some());
            })
        };
        drop(raw_buffer);
        ctx.queue.submit([encoder.finish()]).unwrap();
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
    });

#[apply(gpu_test!)]
static METAL_RUST_HAL_TRANSFERS_ON_METAL4: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        if !metal4_available(&ctx.queue) {
            eprintln!("Skipping direct Metal 4 encoding: native queue unavailable");
            return;
        }
        let source = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage: BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        source
            .slice(..)
            .get_mapped_range_mut()
            .unwrap()
            .copy_from_slice(&[1, 2, 3, 4, 9, 8, 7, 6]);
        source.unmap();
        let destination = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // SAFETY: all HAL objects come from this device and stay live through completion.
        unsafe {
            let device = ctx.device.as_hal::<wgpu::hal::api::Metal>().unwrap();
            let queue = ctx.queue.as_hal::<wgpu::hal::api::Metal>().unwrap();
            let source_raw = {
                let guard = source.as_hal::<wgpu::hal::api::Metal>().unwrap();
                wgpu::hal::metal::Device::buffer_from_raw(guard.raw_handle().into())
            };
            let destination_raw = {
                let guard = destination.as_hal::<wgpu::hal::api::Metal>().unwrap();
                wgpu::hal::metal::Device::buffer_from_raw(guard.raw_handle().into())
            };
            let native_destination = device.metal_rust_buffer(&destination_raw).unwrap();
            let mut encoder = wgpu::hal::Device::create_command_encoder(
                &*device,
                &wgpu::hal::CommandEncoderDescriptor {
                    label: None,
                    queue: &*queue,
                },
            )
            .unwrap();
            wgpu::hal::CommandEncoder::begin_encoding(&mut encoder, None).unwrap();
            wgpu::hal::CommandEncoder::clear_buffer(&mut encoder, &destination_raw, 0..8);
            wgpu::hal::CommandEncoder::copy_buffer_to_buffer(
                &mut encoder,
                &source_raw,
                &destination_raw,
                core::iter::once(wgpu::hal::BufferCopy {
                    src_offset: 0,
                    dst_offset: 4,
                    size: core::num::NonZeroU64::new(4).unwrap(),
                }),
            );
            let command = wgpu::hal::CommandEncoder::end_encoding(&mut encoder).unwrap();
            let metal4 = command.metal4_encode_transfers(&device).unwrap().unwrap();
            let native_queue = device.metal_rust_device().new_mtl4_command_queue().unwrap();
            native_queue
                .submit(vec![metal4], None)
                .unwrap()
                .wait()
                .unwrap();
            assert_eq!(
                native_destination.read(0, 8).unwrap(),
                &[0, 0, 0, 0, 1, 2, 3, 4]
            );
            drop(command);
        }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_USES_METAL4_TRANSFER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        let source = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage: BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        source
            .slice(..)
            .get_mapped_range_mut()
            .unwrap()
            .copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        source.unmap();
        let destination = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut initialize = ctx.device.create_command_encoder(&Default::default());
        initialize.clear_buffer(&destination, 0, None);
        ctx.queue.submit([initialize.finish()]).unwrap();
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }
            .unwrap()
            .metal4_transfer_submissions();
        let mut copy = ctx.device.create_command_encoder(&Default::default());
        copy.copy_buffer_to_buffer(&source, 0, &destination, 0, 8);
        ctx.queue.submit([copy.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }
            .unwrap()
            .metal4_transfer_submissions();
        assert!(
            !metal4_available(&ctx.queue) || after > before,
            "normal wgpu submission did not reach the Metal 4 queue"
        );
        destination
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        assert_eq!(
            &*destination.slice(..).get_mapped_range().unwrap(),
            &[1, 2, 3, 4, 5, 6, 7, 8]
        );
        destination.unmap();
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_MIXED_SUBMISSION_ORDER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        let source = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage: BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        source
            .slice(..)
            .get_mapped_range_mut()
            .unwrap()
            .copy_from_slice(&[11, 22, 33, 44, 55, 66, 77, 88]);
        source.unmap();
        let middle = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let intermediate = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }
            .unwrap()
            .metal4_transfer_submissions();
        let mut first = ctx.device.create_command_encoder(&Default::default());
        first.copy_buffer_to_buffer(&source, 0, &middle, 0, 8);
        ctx.queue.submit([first.finish()]).unwrap();
        let mut second = ctx.device.create_command_encoder(&Default::default());
        second.insert_debug_marker("force legacy path");
        second.copy_buffer_to_buffer(&middle, 0, &intermediate, 0, 8);
        ctx.queue.submit([second.finish()]).unwrap();
        let mut third = ctx.device.create_command_encoder(&Default::default());
        third.copy_buffer_to_buffer(&intermediate, 0, &output, 0, 8);
        ctx.queue.submit([third.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }
            .unwrap()
            .metal4_transfer_submissions();
        assert!(
            !metal4_available(&ctx.queue) || after >= before + 2,
            "expected native transfers around the legacy batch"
        );
        output
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        assert_eq!(
            &*output.slice(..).get_mapped_range().unwrap(),
            &[11, 22, 33, 44, 55, 66, 77, 88]
        );
        output.unmap();
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_TEXTURE_COPY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        };
        let make_texture = || {
            ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let source = make_texture();
        let destination = make_texture();
        let mut init = ctx.device.create_command_encoder(&Default::default());
        for texture in [&source, &destination] {
            let view = texture.create_view(&Default::default());
            let color = if core::ptr::eq(texture, &source) {
                wgpu::Color::RED
            } else {
                wgpu::Color::BLACK
            };
            let attachments = [Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(color),
                    store: wgpu::StoreOp::Store,
                },
            })];
            drop(init.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &attachments,
                ..Default::default()
            }));
        }
        ctx.queue.submit([init.finish()]).unwrap();
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }
            .unwrap()
            .metal4_transfer_submissions();
        let mut copy = ctx.device.create_command_encoder(&Default::default());
        copy.copy_texture_to_texture(source.as_image_copy(), destination.as_image_copy(), size);
        ctx.queue.submit([copy.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }
            .unwrap()
            .metal4_transfer_submissions();
        assert!(
            !metal4_available(&ctx.queue) || after > before,
            "texture copy did not enter Metal 4"
        );
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 1024,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut read = ctx.device.create_command_encoder(&Default::default());
        read.copy_texture_to_buffer(
            destination.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(4),
                },
            },
            size,
        );
        ctx.queue.submit([read.finish()]).unwrap();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap();
        for row in 0..4 {
            for col in 0..4 {
                assert_eq!(
                    &bytes[row * 256 + col * 4..row * 256 + col * 4 + 4],
                    &[255, 0, 0, 255]
                );
            }
        }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_BUFFER_TEXTURE_COPY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let source = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 1024,
            usage: BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        {
            let mut bytes = [0u8; 1024];
            for row in 0..4 {
                for col in 0..4 {
                    bytes[row * 256 + col * 4..row * 256 + col * 4 + 4]
                        .copy_from_slice(&[row as u8, col as u8, 91, 255]);
                }
            }
            source
                .slice(..)
                .get_mapped_range_mut()
                .unwrap()
                .copy_from_slice(&bytes);
        }
        source.unmap();
        let destination = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 1024,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view = texture.create_view(&Default::default());
        let mut init = ctx.device.create_command_encoder(&Default::default());
        let attachments = [Some(wgpu::RenderPassColorAttachment {
            view: &view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })];
        drop(init.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &attachments,
            ..Default::default()
        }));
        init.clear_buffer(&destination, 0, None);
        ctx.queue.submit([init.finish()]).unwrap();
        let counter = || {
            unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }
                .unwrap()
                .metal4_transfer_submissions()
        };
        let before = counter();
        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(256),
            rows_per_image: Some(4),
        };
        let mut upload = ctx.device.create_command_encoder(&Default::default());
        upload.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &source,
                layout,
            },
            texture.as_image_copy(),
            size,
        );
        ctx.queue.submit([upload.finish()]).unwrap();
        assert!(
            !metal4_available(&ctx.queue) || counter() > before,
            "buffer-to-texture copy did not enter Metal 4"
        );
        let before_read = counter();
        let mut read = ctx.device.create_command_encoder(&Default::default());
        read.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &destination,
                layout,
            },
            size,
        );
        ctx.queue.submit([read.finish()]).unwrap();
        assert!(
            !metal4_available(&ctx.queue) || counter() > before_read,
            "texture-to-buffer copy did not enter Metal 4"
        );
        destination
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        let bytes = destination.slice(..).get_mapped_range().unwrap();
        for row in 0..4 {
            for col in 0..4 {
                assert_eq!(
                    &bytes[row * 256 + col * 4..row * 256 + col * 4 + 4],
                    &[row as u8, col as u8, 91, 255]
                );
            }
        }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_COMPUTE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage,read_write> data: array<u32, 1>; @compute @workgroup_size(1) fn main() { data[0] += 1u; }".into()) });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] });
        ctx.queue.write_buffer(&buffer, 0, &41u32.to_ne_bytes());
        ctx.queue.submit([]).unwrap();
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &group, &[]); pass.dispatch_workgroups(1,1,1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu compute did not enter Metal 4");
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&buffer, 0, &readback, 0, 4); ctx.queue.submit([encoder.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(&*readback.slice(..).get_mapped_range().unwrap(), &42u32.to_ne_bytes());
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_COMPUTE_RUNTIME: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage,read_write> data: array<u32>; @compute @workgroup_size(1) fn main() { data[0] += arrayLength(&data); }".into()) });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] });
        ctx.queue.write_buffer(&buffer, 0, &41u32.to_ne_bytes());
        ctx.queue.submit([]).unwrap();
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &group, &[]); pass.dispatch_workgroups(1,1,1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu compute did not enter Metal 4");
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&buffer, 0, &readback, 0, 4); ctx.queue.submit([encoder.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(&*readback.slice(..).get_mapped_range().unwrap(), &42u32.to_ne_bytes());
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_COMPUTE_FOLLOWED_BY_COPY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage,read_write> data: array<u32, 1>; @compute @workgroup_size(1) fn main() { data[0] += 1u; }".into()) });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] });
        ctx.queue.write_buffer(&buffer, 0, &41u32.to_ne_bytes());
        ctx.queue.submit([]).unwrap();
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &group, &[]); pass.dispatch_workgroups(1,1,1); }
        encoder.copy_buffer_to_buffer(&buffer, 0, &readback, 0, 4);
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        assert!(!metal4_available(&ctx.queue) || after > before, "compute preceding a transfer should use Metal 4");
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(&*readback.slice(..).get_mapped_range().unwrap(), &42u32.to_ne_bytes());
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_COMPUTE_MULTIPLE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage,read_write> data: array<u32, 1>; @compute @workgroup_size(1) fn main() { data[0] += 1u; }".into()) });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] });
        ctx.queue.write_buffer(&buffer, 0, &41u32.to_ne_bytes());
        ctx.queue.submit([]).unwrap();
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &group, &[]); pass.dispatch_workgroups(1,1,1); pass.dispatch_workgroups(1,1,1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu compute did not enter Metal 4");
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&buffer, 0, &readback, 0, 4); ctx.queue.submit([encoder.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(&*readback.slice(..).get_mapped_range().unwrap(), &43u32.to_ne_bytes());
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_COMPUTE_INDIRECT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage,read_write> data: array<u32, 1>; @compute @workgroup_size(1) fn main() { data[0] += 1u; }".into()) });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] });
        let indirect = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 12, usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST, mapped_at_creation: false });
        ctx.queue.write_buffer(&indirect, 0, &[1,0,0,0,1,0,0,0,1,0,0,0]);
        ctx.queue.write_buffer(&buffer, 0, &41u32.to_ne_bytes());
        ctx.queue.submit([]).unwrap();
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &group, &[]); pass.dispatch_workgroups_indirect(&indirect, 0); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        assert!(!metal4_available(&ctx.queue) || after > before, "validated indirect dispatch should enter Metal 4");
        let invalid = [ctx.device.limits().max_compute_workgroups_per_dimension + 1, 1, 1];
        let bytes: Vec<u8> = invalid.iter().flat_map(|n| n.to_ne_bytes()).collect();
        ctx.queue.write_buffer(&indirect, 0, &bytes); ctx.queue.submit([]).unwrap();
        let mut invalid_encoder = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = invalid_encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &group, &[]); pass.dispatch_workgroups_indirect(&indirect, 0); }
        ctx.queue.submit([invalid_encoder.finish()]).unwrap();
        let after_invalid = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        assert!(!metal4_available(&ctx.queue) || after_invalid > after, "invalid indirect arguments must be validated on Metal 4");
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&buffer, 0, &readback, 0, 4); ctx.queue.submit([encoder.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(&*readback.slice(..).get_mapped_range().unwrap(), &42u32.to_ne_bytes());
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_COMPUTE_REBIND: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let make = || ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let first = make(); let second = make();
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 8, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read_write> data: array<u32, 1>; @compute @workgroup_size(1) fn main() { data[0] += 1u; }".into()) });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let layout = pipeline.get_bind_group_layout(0);
        let make_group = |buffer: &wgpu::Buffer| ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] });
        let first_group = make_group(&first); let second_group = make_group(&second);
        ctx.queue.write_buffer(&first, 0, &41u32.to_ne_bytes()); ctx.queue.write_buffer(&second, 0, &99u32.to_ne_bytes()); ctx.queue.submit([]).unwrap();
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &first_group, &[]); pass.dispatch_workgroups(1,1,1); pass.set_bind_group(0, &second_group, &[]); pass.dispatch_workgroups(1,1,1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "rebinding should use Metal 4");
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_buffer_to_buffer(&first, 0, &readback, 0, 4); copy.copy_buffer_to_buffer(&second, 0, &readback, 4, 4); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let mapped = readback.slice(..).get_mapped_range().unwrap(); assert_eq!(&mapped[..4], &42u32.to_ne_bytes()); assert_eq!(&mapped[4..8], &100u32.to_ne_bytes());
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_COMPUTE_PIPELINE_SWITCH: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let layout = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None }] });
        let pipeline_layout = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let make_pipeline = |value: u32| {
            let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(format!("@group(0) @binding(0) var<storage,read_write> data: array<u32, 1>; @compute @workgroup_size({value}) fn main(@builtin(local_invocation_index) i: u32) {{ if i == {}u {{ data[0] += {value}u; }} }}", value - 1).into()) });
            ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: Some(&pipeline_layout), module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None })
        };
        let first = make_pipeline(1); let second = make_pipeline(2);
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] });
        ctx.queue.write_buffer(&buffer, 0, &41u32.to_ne_bytes()); ctx.queue.submit([]).unwrap();
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&first); pass.set_bind_group(0, &group, &[]); pass.dispatch_workgroups(1, 1, 1); pass.set_pipeline(&second); pass.dispatch_workgroups(1, 1, 1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "pipeline switching should use Metal 4");
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_buffer_to_buffer(&buffer, 0, &readback, 0, 4); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(&*readback.slice(..).get_mapped_range().unwrap(), &44u32.to_ne_bytes());
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_COMPUTE_INDIRECT_RESTORE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let make = || ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let left = make(); let right = make(); let output = make();
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let indirect = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 12, usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST, mapped_at_creation: false });
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage,read> a: array<u32, 1>; @group(0) @binding(1) var<storage,read> b: array<u32, 1>; @group(0) @binding(2) var<storage,read_write> out: array<u32, 1>; @compute @workgroup_size(1) fn main() { out[0] = a[0] + b[0]; }".into()) });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: left.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: right.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: output.as_entire_binding() },
        ] });
        ctx.queue.write_buffer(&left, 0, &19u32.to_ne_bytes()); ctx.queue.write_buffer(&right, 0, &23u32.to_ne_bytes()); ctx.queue.write_buffer(&output, 0, &0u32.to_ne_bytes());
        ctx.queue.write_buffer(&indirect, 0, &[1,0,0,0,1,0,0,0,1,0,0,0]); ctx.queue.submit([]).unwrap();
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &group, &[]); pass.dispatch_workgroups_indirect(&indirect, 0); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "indirect validation and restored bindings must use Metal 4");
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_buffer_to_buffer(&output, 0, &readback, 0, 4); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(&*readback.slice(..).get_mapped_range().unwrap(), &42u32.to_ne_bytes());
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); return vec4(p[i], 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0, 0.0, 0.0, 1.0); }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_scissor_rect(1, 1, 2, 2); pass.draw(0..3, 2..3); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu render did not use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && (1..3).contains(&col) { [255,0,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_MSAA_RESOLVE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let multisampled = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 4, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
        let multisampled_view = multisampled.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); return vec4(p[i], 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0, 0.0, 0.0, 1.0); }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: wgpu::MultisampleState { count: 4, ..Default::default() }, fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &multisampled_view, resolve_target: Some(&view), depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Discard } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_scissor_rect(1, 1, 2, 2); pass.draw(0..3, 2..3); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu render did not use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && (1..3).contains(&col) { [255,0,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_MSAA_STORE_LOAD: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let multisampled = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 4, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
        let multisampled_view = multisampled.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); return vec4(p[i], 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0, 0.0, 0.0, 1.0); }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: wgpu::MultisampleState { count: 4, ..Default::default() }, fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &multisampled_view, resolve_target: Some(&view), depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_scissor_rect(1, 1, 2, 2); pass.draw(0..3, 2..3); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &multisampled_view, resolve_target: Some(&view), depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Discard } })]; let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after >= before + 2, "both MSAA passes must use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && (1..3).contains(&col) { [255,0,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_MSAA_STORE_THEN_RESOLVE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let multisampled = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 4, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
        let multisampled_view = multisampled.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); return vec4(p[i], 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0, 0.0, 0.0, 1.0); }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: wgpu::MultisampleState { count: 4, ..Default::default() }, fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &multisampled_view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_scissor_rect(1, 1, 2, 2); pass.draw(0..3, 2..3); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &multisampled_view, resolve_target: Some(&view), depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Discard } })]; let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after >= before + 2, "both MSAA passes must use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && (1..3).contains(&col) { [255,0,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_VERTEX: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4(p, 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0, 0.0, 0.0, 1.0); }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 }] })] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let vertex = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 32, usage: BufferUsages::VERTEX | BufferUsages::COPY_DST, mapped_at_creation: false });
        let coordinates: [f32; 8] = [0.0, 0.0, -1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let bytes: Vec<u8> = coordinates.iter().flat_map(|v| v.to_ne_bytes()).collect();
        ctx.queue.write_buffer(&vertex, 0, &bytes);
        let empty_vertex = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 24, usage: BufferUsages::VERTEX, mapped_at_creation: false });
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_vertex_buffer(0, vertex.slice(8..)); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_scissor_rect(1, 1, 1, 2); pass.draw(0..3, 2..3); pass.set_vertex_buffer(0, empty_vertex.slice(..)); pass.set_scissor_rect(2, 1, 1, 2); pass.draw(0..3, 2..3); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu render did not use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && col == 1 { [255,0,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_INDEXED: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4(p, 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0, 0.0, 0.0, 1.0); }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 }] })] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let vertex = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 32, usage: BufferUsages::VERTEX | BufferUsages::COPY_DST, mapped_at_creation: false });
        let coordinates: [f32; 8] = [0.0, 0.0, -1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let bytes: Vec<u8> = coordinates.iter().flat_map(|v| v.to_ne_bytes()).collect();
        ctx.queue.write_buffer(&vertex, 0, &bytes);
        let indices16 = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 12, usage: BufferUsages::INDEX | BufferUsages::COPY_DST, mapped_at_creation: false });
        let words: [u16; 6] = [0, 0, 0, 1, 2, 0];
        let index_bytes: Vec<u8> = words.iter().flat_map(|v| v.to_ne_bytes()).collect();
        ctx.queue.write_buffer(&indices16, 0, &index_bytes);
        let indices32 = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: BufferUsages::INDEX | BufferUsages::COPY_DST, mapped_at_creation: false });
        let words32: [u32; 4] = [0, 0, 1, 2];
        let bytes32: Vec<u8> = words32.iter().flat_map(|v| v.to_ne_bytes()).collect();
        ctx.queue.write_buffer(&indices32, 0, &bytes32);
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_vertex_buffer(0, vertex.slice(..)); pass.set_index_buffer(indices16.slice(2..), wgpu::IndexFormat::Uint16); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_scissor_rect(1, 1, 1, 2); pass.draw_indexed(1..4, 1, 2..3); pass.set_vertex_buffer(0, vertex.slice(8..)); pass.set_index_buffer(indices32.slice(4..), wgpu::IndexFormat::Uint32); pass.set_scissor_rect(2, 1, 1, 2); pass.draw_indexed(0..3, 0, 0..1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu render did not use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && (1..3).contains(&col) { [255,0,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_ATTACHMENT_SUBRESOURCES: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            TestParameters::default()
                .test_features_limits()
                .skip(FailureCase::backend(Backends::all() - Backends::METAL)),
        )
        .run_async(|ctx| async move {
            let size = wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 2,
            };
            let make_texture = |format| {
                ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size,
                    mip_level_count: 2,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            };
            let color = make_texture(wgpu::TextureFormat::Rgba8Unorm);
            let depth = make_texture(wgpu::TextureFormat::Depth32Float);
            let view_desc = |level, layer| wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: level,
                mip_level_count: Some(1),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            };
            let untouched = color.create_view(&view_desc(0, 0));
            let selected = color.create_view(&view_desc(1, 1));
            let layer_only = color.create_view(&view_desc(0, 1));
            let selected_depth = depth.create_view(&view_desc(1, 1));
            let mut init = ctx.device.create_command_encoder(&Default::default());
            {
                let attachments = [Some(wgpu::RenderPassColorAttachment {
                    view: &untouched,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                        store: wgpu::StoreOp::Store,
                    },
                })];
                let _pass = init.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &attachments,
                    ..Default::default()
                });
            }
            ctx.queue.submit([init.finish()]).unwrap();
            let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }
                .unwrap()
                .metal4_render_submissions();
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            {
                let attachments = [Some(wgpu::RenderPassColorAttachment {
                    view: &selected,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::RED),
                        store: wgpu::StoreOp::Store,
                    },
                })];
                let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &attachments,
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &selected_depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.375),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            ctx.queue.submit([encoder.finish()]).unwrap();
            let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }
                .unwrap()
                .metal4_render_submissions();
            assert!(
                !metal4_available(&ctx.queue) || after > before,
                "mip/layer render pass did not use Metal 4"
            );
            let mut layer_pass = ctx.device.create_command_encoder(&Default::default());
            {
                let attachments = [Some(wgpu::RenderPassColorAttachment {
                    view: &layer_only,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::GREEN),
                        store: wgpu::StoreOp::Store,
                    },
                })];
                let _pass = layer_pass.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &attachments,
                    ..Default::default()
                });
            }
            ctx.queue.submit([layer_pass.finish()]).unwrap();
            let after_layer = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }
                .unwrap()
                .metal4_render_submissions();
            assert!(
                !metal4_available(&ctx.queue) || after_layer > after,
                "array-layer render pass did not use Metal 4"
            );
            let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 4096,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut copy = ctx.device.create_command_encoder(&Default::default());
            for (texture, mip, layer, offset, extent) in [
                (&color, 0, 0, 0, 4),
                (&color, 1, 1, 1024, 2),
                (&depth, 1, 1, 2048, 2),
                (&color, 0, 1, 3072, 4),
            ] {
                let mut source = texture.as_image_copy();
                source.mip_level = mip;
                source.origin.z = layer;
                copy.copy_texture_to_buffer(
                    source,
                    wgpu::TexelCopyBufferInfo {
                        buffer: &readback,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset,
                            bytes_per_row: Some(256),
                            rows_per_image: None,
                        },
                    },
                    wgpu::Extent3d {
                        width: extent,
                        height: extent,
                        depth_or_array_layers: 1,
                    },
                );
            }
            ctx.queue.submit([copy.finish()]).unwrap();
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, |result| result.unwrap());
            ctx.async_poll(wgpu::PollType::wait_indefinitely())
                .await
                .unwrap();
            let bytes = readback.slice(..).get_mapped_range().unwrap();
            for row in 0..4 {
                for col in 0..4 {
                    let offset = row * 256 + col * 4;
                    assert_eq!(&bytes[offset..offset + 4], &[0, 0, 255, 255]);
                    assert_eq!(&bytes[3072 + offset..3076 + offset], &[0, 255, 0, 255]);
                }
            }
            for row in 0..2 {
                for col in 0..2 {
                    let offset = row * 256 + col * 4;
                    assert_eq!(&bytes[1024 + offset..1028 + offset], &[255, 0, 0, 255]);
                    assert_eq!(
                        f32::from_ne_bytes(bytes[2048 + offset..2052 + offset].try_into().unwrap()),
                        0.375
                    );
                }
            }
        });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_BLEND_CONSTANTS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let target = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = target.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { let p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); return vec4(p[i],0.0,1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0); }".into()) });
        let blend = wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Constant, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add }, alpha: wgpu::BlendComponent::REPLACE };
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_blend_constant(wgpu::Color::RED); pass.set_scissor_rect(0, 0, 2, 4); pass.draw(0..3, 0..1); pass.set_blend_constant(wgpu::Color::GREEN); pass.set_scissor_rect(2, 0, 2, 4); pass.draw(0..3, 0..1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        assert!(!metal4_available(&ctx.queue) || after > before, "blend constants caused Metal 4 fallback");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default());
        copy.copy_texture_to_buffer(target.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size);
        ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |result| result.unwrap());
        ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap();
        for row in 0..4 { for col in 0..4 { let offset = row * 256 + col * 4; let expected = if col < 2 { [255, 0, 0, 255] } else { [0, 255, 0, 255] }; assert_eq!(&bytes[offset..offset + 4], &expected, "color at ({col}, {row})"); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_DEPTH_ONLY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let depth = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Depth32Float, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = depth.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { let p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); return vec4(p[i],0.25,1.0); }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(), bias: Default::default() }), multisample: Default::default(), fragment: None, multiview_mask: None, cache: None });
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &[], depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }), ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_scissor_rect(1, 1, 2, 2); pass.draw(0..3, 0..1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        assert!(!metal4_available(&ctx.queue) || after > before, "depth-only pass did not enter Metal 4");
        let mut load = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = load.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &[], depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: None }), ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_scissor_rect(1, 1, 2, 2); pass.draw(0..3, 0..1); }
        ctx.queue.submit([load.finish()]).unwrap();
        let after_load = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        assert!(!metal4_available(&ctx.queue) || after_load > after, "depth-only load pass did not enter Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default());
        copy.copy_texture_to_buffer(depth.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size);
        ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |result| result.unwrap());
        ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap();
        for row in 0..4 { for col in 0..4 { let offset = row * 256 + col * 4; let actual = f32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap()); let expected = if (1..3).contains(&row) && (1..3).contains(&col) { 0.25 } else { 1.0 }; assert_eq!(actual, expected, "depth at ({col}, {row})"); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_DEPTH: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("struct Out { @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> }; @vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32) -> Out { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); var out: Out; out.pos = vec4(p[i], select(0.2, 0.8, instance == 1u), 1.0); out.color = select(vec4(1.0,0.0,0.0,1.0),vec4(0.0,1.0,0.0,1.0),instance == 1u); return out; } @fragment fn fs(input: Out) -> @location(0) vec4<f32> { return input.color; }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(), bias: Default::default() }), multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let depth = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Depth32Float, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
        let depth_view = depth.create_view(&Default::default());
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }), ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_scissor_rect(1, 1, 2, 2); pass.draw(0..3, 0..1); pass.draw(0..3, 1..2); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu render did not use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && (1..3).contains(&col) { [255,0,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_MSAA_DEPTH: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let multisampled = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 4, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
        let multisampled_view = multisampled.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("struct Out { @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> }; @vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32) -> Out { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); var out: Out; out.pos = vec4(p[i], select(0.2, 0.8, instance == 1u), 1.0); out.color = select(vec4(1.0,0.0,0.0,1.0),vec4(0.0,1.0,0.0,1.0),instance == 1u); return out; } @fragment fn fs(input: Out) -> @location(0) vec4<f32> { return input.color; }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(), bias: Default::default() }), multisample: wgpu::MultisampleState { count: 4, ..Default::default() }, fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let depth = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 4, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Depth32Float, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
        let depth_view = depth.create_view(&Default::default());
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &multisampled_view, resolve_target: Some(&view), depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Discard } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }), ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_scissor_rect(1, 1, 2, 2); pass.draw(0..3, 0..1); pass.draw(0..3, 1..2); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu render did not use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && (1..3).contains(&col) { [255,0,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_DEPTH_LOAD: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("struct Out { @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> }; @vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32) -> Out { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); var out: Out; out.pos = vec4(p[i], select(0.2, 0.8, instance == 1u), 1.0); out.color = select(vec4(1.0,0.0,0.0,1.0),vec4(0.0,1.0,0.0,1.0),instance == 1u); return out; } @fragment fn fs(input: Out) -> @location(0) vec4<f32> { return input.color; }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(), bias: Default::default() }), multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let depth = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Depth32Float, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
        let depth_view = depth.create_view(&Default::default());
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }), ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_scissor_rect(1, 1, 2, 2); pass.draw(0..3, 0..1); pass.draw(0..3, 1..2); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let mut encoder2 = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder2.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: None }), ..Default::default() }); pass.set_pipeline(&pipeline); pass.draw(0..3, 1..2); }
        ctx.queue.submit([encoder2.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after >= before + 2, "both depth passes must use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && (1..3).contains(&col) { [0,0,0,255] } else { [0,255,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_MSAA_DEPTH_LOAD: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let multisampled = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 4, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
        let multisampled_view = multisampled.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("struct Out { @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> }; @vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32) -> Out { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); var out: Out; out.pos = vec4(p[i], select(0.2, 0.8, instance == 1u), 1.0); out.color = select(vec4(1.0,0.0,0.0,1.0),vec4(0.0,1.0,0.0,1.0),instance == 1u); return out; } @fragment fn fs(input: Out) -> @location(0) vec4<f32> { return input.color; }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: Some(wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(), bias: Default::default() }), multisample: wgpu::MultisampleState { count: 4, ..Default::default() }, fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let depth = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 4, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Depth32Float, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
        let depth_view = depth.create_view(&Default::default());
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &multisampled_view, resolve_target: Some(&view), depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Discard } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }), ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_scissor_rect(1, 1, 2, 2); pass.draw(0..3, 0..1); pass.draw(0..3, 1..2); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let mut encoder2 = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &multisampled_view, resolve_target: Some(&view), depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Discard } })]; let mut pass = encoder2.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: None }), ..Default::default() }); pass.set_pipeline(&pipeline); pass.draw(0..3, 1..2); }
        ctx.queue.submit([encoder2.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after >= before + 2, "both depth passes must use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && (1..3).contains(&col) { [0,0,0,255] } else { [0,255,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_BINDINGS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<uniform> color: vec4<f32>; @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); return vec4(p[i] * color.a, 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return color; }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let make_group = |values: [f32; 4]| {
            let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST, mapped_at_creation: false });
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect(); ctx.queue.write_buffer(&buffer, 0, &bytes);
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] })
        };
        let red = make_group([1.0, 0.0, 0.0, 1.0]); let green = make_group([0.0, 1.0, 0.0, 1.0]);
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_bind_group(0, &red, &[]); pass.set_scissor_rect(1, 1, 1, 2); pass.draw(0..3, 0..1); pass.set_bind_group(0, &green, &[]); pass.set_scissor_rect(2, 1, 1, 2); pass.draw(0..3, 0..1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu render did not use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && col == 1 { [255,0,0,255] } else if (1..3).contains(&row) && col == 2 { [0,255,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_TEXTURE_BINDINGS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var input_tex: texture_2d<f32>; @group(0) @binding(1) var input_sampler: sampler; @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); return vec4(p[i], 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return textureSampleLevel(input_tex, input_sampler, vec2(0.5,0.5), 0.0); }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let sampler = ctx.device.create_sampler(&Default::default());
        let make_group = |color: wgpu::Color| {
            let source = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
            let source_view = source.create_view(&Default::default());
            let mut clear = ctx.device.create_command_encoder(&Default::default());
            { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &source_view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(color), store: wgpu::StoreOp::Store } })]; let _pass = clear.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); }
            ctx.queue.submit([clear.finish()]).unwrap();
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&source_view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) }] })
        };
        let red = make_group(wgpu::Color { r: 1.0, g: 0.0, b: 0.0, a: 1.0 }); let green = make_group(wgpu::Color { r: 0.0, g: 1.0, b: 0.0, a: 1.0 });
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_bind_group(0, &red, &[]); pass.set_scissor_rect(1, 1, 1, 2); pass.draw(0..3, 0..1); pass.set_bind_group(0, &green, &[]); pass.set_scissor_rect(2, 1, 1, 2); pass.draw(0..3, 0..1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu render did not use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && col == 1 { [255,0,0,255] } else if (1..3).contains(&row) && col == 2 { [0,255,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_RUNTIME_LENGTH: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read> data: array<u32>; @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); let scale = select(0.0, 1.0, arrayLength(&data) > 0u); return vec4(p[i] * scale, 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return select(vec4(0.0,1.0,0.0,1.0), vec4(1.0,0.0,0.0,1.0), arrayLength(&data) == 1u); }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let make_group = |size| {
            let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: BufferUsages::STORAGE, mapped_at_creation: false });
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] })
        };
        let red = make_group(4); let green = make_group(8);
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_bind_group(0, &red, &[]); pass.set_scissor_rect(1, 1, 1, 2); pass.draw(0..3, 0..1); pass.set_bind_group(0, &green, &[]); pass.set_scissor_rect(2, 1, 1, 2); pass.draw(0..3, 0..1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu render did not use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && col == 1 { [255,0,0,255] } else if (1..3).contains(&row) && col == 2 { [0,255,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_RUNTIME_VERTEX_LENGTH: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read> data: array<u32>; @vertex fn vs(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { let scale = select(0.0, 1.0, arrayLength(&data) > 0u); return vec4(p * scale, 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return select(vec4(0.0,1.0,0.0,1.0), vec4(1.0,0.0,0.0,1.0), arrayLength(&data) == 1u); }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &[wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 }] })] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let make_group = |size| {
            let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: BufferUsages::STORAGE, mapped_at_creation: false });
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] })
        };
        let red = make_group(4); let green = make_group(8);
        let vertex = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 24, usage: BufferUsages::VERTEX | BufferUsages::COPY_DST, mapped_at_creation: false });
        let coords: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let bytes: Vec<u8> = coords.iter().flat_map(|v| v.to_ne_bytes()).collect(); ctx.queue.write_buffer(&vertex, 0, &bytes);
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_vertex_buffer(0, vertex.slice(..)); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_bind_group(0, &red, &[]); pass.set_scissor_rect(1, 1, 1, 2); pass.draw(0..3, 0..1); pass.set_bind_group(0, &green, &[]); pass.set_scissor_rect(2, 1, 1, 2); pass.draw(0..3, 0..1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu render did not use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && col == 1 { [255,0,0,255] } else if (1..3).contains(&row) && col == 2 { [0,255,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_COLOR_LOAD: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<uniform> color: vec4<f32>; @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); return vec4(p[i] * color.a, 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return color; }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let make_group = |values: [f32; 4]| {
            let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST, mapped_at_creation: false });
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect(); ctx.queue.write_buffer(&buffer, 0, &bytes);
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] })
        };
        let red = make_group([1.0, 0.0, 0.0, 1.0]); let green = make_group([0.0, 1.0, 0.0, 1.0]);
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_bind_group(0, &red, &[]); pass.set_scissor_rect(1, 1, 1, 2); pass.draw(0..3, 0..1); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let mut second = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })]; let mut pass = second.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &green, &[]); pass.set_scissor_rect(2, 1, 1, 2); pass.draw(0..3, 0..1); }
        ctx.queue.submit([second.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after >= before + 2, "both render passes must use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && col == 1 { [255,0,0,255] } else if (1..3).contains(&row) && col == 2 { [0,255,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_BATCH: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<uniform> color: vec4<f32>; @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); return vec4(p[i] * color.a, 0.0, 1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return color; }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let make_group = |values: [f32; 4]| {
            let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST, mapped_at_creation: false });
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect(); ctx.queue.write_buffer(&buffer, 0, &bytes);
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] })
        };
        let red = make_group([1.0, 0.0, 0.0, 1.0]); let green = make_group([0.0, 1.0, 0.0, 1.0]);
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_bind_group(0, &red, &[]); pass.set_scissor_rect(1, 1, 1, 2); pass.draw(0..3, 0..1); }
        let first = encoder.finish();
        let mut second = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })]; let mut pass = second.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &green, &[]); pass.set_scissor_rect(2, 1, 1, 2); pass.draw(0..3, 0..1); }
        ctx.queue.submit([first, second.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after >= before + 2, "both render passes must use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && col == 1 { [255,0,0,255] } else if (1..3).contains(&row) && col == 2 { [0,255,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_MRT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = texture.create_view(&Default::default());
        let texture2 = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view2 = texture2.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { var p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); return vec4(p[i], 0.0, 1.0); } struct FragOut { @location(0) red: vec4<f32>, @location(2) green: vec4<f32> }; @fragment fn fs() -> FragOut { var out: FragOut; out.red = vec4(1.0,0.0,0.0,1.0); out.green = vec4(0.0,1.0,0.0,1.0); return out; }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL }), None, Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } }), None, Some(wgpu::RenderPassColorAttachment { view: &view2, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_viewport(0.0, 0.0, 4.0, 4.0, 0.0, 1.0); pass.set_scissor_rect(1, 1, 2, 2); pass.draw(0..3, 2..3); }
        ctx.queue.submit([encoder.finish()]).unwrap();
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "ordinary wgpu render did not use Metal 4");
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 2048, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); copy.copy_texture_to_buffer(texture2.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: 1024, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap(); for row in 0..4 { for col in 0..4 { let expected = if (1..3).contains(&row) && (1..3).contains(&col) { [255,0,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[row*256+col*4..row*256+col*4+4], &expected); let expected2 = if (1..3).contains(&row) && (1..3).contains(&col) { [0,255,0,255] } else { [0,0,0,255] }; assert_eq!(&bytes[1024+row*256+col*4..1024+row*256+col*4+4], &expected2); } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_COMPUTE_THREADS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage,read_write> data: array<u32, 1>; @compute @workgroup_size(1) fn main() { data[0] += 1u; }".into()) });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] });
        ctx.queue.write_buffer(&buffer, 0, &40u32.to_ne_bytes());
        ctx.queue.submit([]).unwrap();
        let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        let commands: Vec<_> = (0..2).map(|_| {
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            { let mut pass = encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &group, &[]); pass.dispatch_workgroups(1,1,1); }
            encoder.finish()
        }).collect();
        std::thread::scope(|scope| {
            for command in commands { let queue = &ctx.queue; scope.spawn(move || { queue.submit([command]).unwrap(); }); }
        });
        let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_compute_submissions();
        assert!(!metal4_available(&ctx.queue) || after >= before + 2, "both thread submissions must enter Metal 4");
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&buffer, 0, &readback, 0, 4); ctx.queue.submit([encoder.finish()]).unwrap();
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        assert_eq!(&*readback.slice(..).get_mapped_range().unwrap(), &42u32.to_ne_bytes());
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_INDIRECT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let arguments = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 128, usage: BufferUsages::STORAGE | BufferUsages::INDIRECT, mapped_at_creation: false });
        let index = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 12, usage: BufferUsages::INDEX | BufferUsages::COPY_DST, mapped_at_creation: false });
        ctx.queue.write_buffer(&index, 0, &[9, 0, 9, 0, 0, 0, 1, 0, 2, 0, 0, 0]);
        let compute_shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read_write> args: array<u32>; @compute @workgroup_size(1) fn main() { args[8]=3u; args[9]=1u; args[10]=0u; args[11]=0u; args[16]=3u; args[17]=1u; args[18]=1u; args[19]=0u; args[20]=0u; }".into()) });
        let compute_pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &compute_shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &compute_pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: arguments.as_entire_binding() }] });
        let mut producer = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = producer.begin_compute_pass(&Default::default()); pass.set_pipeline(&compute_pipeline); pass.set_bind_group(0, &group, &[]); pass.dispatch_workgroups(1, 1, 1); }
        ctx.queue.submit([producer.finish()]).unwrap();
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let target = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = target.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { let p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); return vec4(p[i],0.0,1.0); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0,0.0,0.0,1.0); }".into()) });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4096, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        for (case, indexed, visible) in [(0, false, true), (1, true, true), (2, false, false), (3, true, false)] {
            let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); if indexed { pass.set_index_buffer(index.slice(2..10), wgpu::IndexFormat::Uint16); pass.draw_indexed_indirect(&arguments, if visible { 64 } else { 96 }); } else { pass.draw_indirect(&arguments, if visible { 32 } else { 96 }); } }
            ctx.queue.submit([encoder.finish()]).unwrap();
            let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
            assert!(!metal4_available(&ctx.queue) || after > before, "indirect render did not use Metal 4 (indexed={indexed})");
            let mut copy = ctx.device.create_command_encoder(&Default::default());
            copy.copy_texture_to_buffer(target.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: case * 1024, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size);
            ctx.queue.submit([copy.finish()]).unwrap();
        }
        drop(group); drop(arguments); drop(index);
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap();
        for case in 0..4 { for row in 0..4 { for col in 0..4 { let offset = case * 1024 + row * 256 + col * 4; let expected = if case < 2 { [255, 0, 0, 255] } else { [0, 0, 0, 255] }; assert_eq!(&bytes[offset..offset+4], &expected); } } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_MULTI_INDIRECT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let arguments = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16384, usage: BufferUsages::STORAGE | BufferUsages::INDIRECT, mapped_at_creation: false });
        let index = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: BufferUsages::INDEX | BufferUsages::COPY_DST, mapped_at_creation: false });
        ctx.queue.write_buffer(&index, 0, &[9,0,0,0,1,0,2,0,3,0,4,0,5,0,0,0]);
        let compute_shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read_write> a: array<u32>; @compute @workgroup_size(1) fn main() { a[4]=3u; a[5]=1u; a[6]=0u; a[7]=0u; a[8]=0u; a[9]=1u; a[10]=0u; a[11]=0u; a[12]=3u; a[13]=1u; a[14]=3u; a[15]=0u; a[16]=3u; a[17]=1u; a[18]=0u; a[19]=0u; a[20]=0u; a[21]=0u; a[22]=1u; a[23]=0u; a[24]=0u; a[25]=0u; a[26]=3u; a[27]=1u; a[28]=3u; a[29]=0u; a[30]=0u; a[2048]=3u; a[2049]=1u; a[2050]=0u; a[2051]=0u; a[4088]=3u; a[4089]=1u; a[4090]=3u; a[4091]=0u; }".into()) });
        let compute = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &compute_shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &compute.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: arguments.as_entire_binding() }] });
        let mut producer = ctx.device.create_command_encoder(&Default::default());
        { let mut pass = producer.begin_compute_pass(&Default::default()); pass.set_pipeline(&compute); pass.set_bind_group(0, &group, &[]); pass.dispatch_workgroups(1, 1, 1); }
        ctx.queue.submit([producer.finish()]).unwrap();
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let target = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
        let view = target.create_view(&Default::default());
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("struct Out { @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> }; @vertex fn vs(@builtin(vertex_index) i: u32) -> Out { let p = array<vec2<f32>,3>(vec2(-1.0,-1.0),vec2(3.0,-1.0),vec2(-1.0,3.0)); var o: Out; o.pos=vec4(p[i % 3u],0.0,1.0); o.color=select(vec4(1.0,0.0,0.0,0.5),vec4(0.0,1.0,0.0,0.5),i >= 3u); return o; } @group(0) @binding(0) var<uniform> tint: vec4<f32>; @fragment fn fs(i: Out) -> @location(0) vec4<f32> { return i.color * tint; }".into()) });
        let blend = wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add }, alpha: wgpu::BlendComponent::REPLACE };
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: None, multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
        let tint = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST, mapped_at_creation: false });
        let tint_values: [f32; 4] = [0.5, 1.0, 1.0, 1.0];
        ctx.queue.write_buffer(&tint, 0, bytemuck::cast_slice(&tint_values));
        let tint_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: tint.as_entire_binding() }] });
        let tint2 = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST, mapped_at_creation: false });
        let tint2_values: [f32; 4] = [0.5, 0.5, 1.0, 1.0];
        ctx.queue.write_buffer(&tint2, 0, bytemuck::cast_slice(&tint2_values));
        let tint_group2 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: tint2.as_entire_binding() }] });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 5120, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        for (case, indexed, count) in [(0, false, 3), (1, true, 3), (2, false, 511), (3, false, 512), (4, false, 3)] {
            let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })]; let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, ..Default::default() }); pass.set_pipeline(&pipeline); pass.set_bind_group(0, &tint_group, &[]); if indexed { pass.set_index_buffer(index.slice(2..14), wgpu::IndexFormat::Uint16); pass.multi_draw_indexed_indirect(&arguments, 64, 3); } else if count > 3 { pass.multi_draw_indirect(&arguments, 8192, count); } else { pass.multi_draw_indirect(&arguments, 16, 3); if case == 4 { pass.set_bind_group(0, &tint_group2, &[]); pass.multi_draw_indirect(&arguments, 16, 3); } } }
            ctx.queue.submit([encoder.finish()]).unwrap();
            let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
            if count < 512 { assert!(!metal4_available(&ctx.queue) || after > before, "multi indirect render did not use Metal 4 (indexed={indexed})"); } else { assert_eq!(after, before, "ICB threshold unexpectedly used the Metal 4 candidate"); }
            let mut copy = ctx.device.create_command_encoder(&Default::default());
            copy.copy_texture_to_buffer(target.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: case * 1024, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size);
            ctx.queue.submit([copy.finish()]).unwrap();
        }
        drop(group); drop(arguments); drop(index); drop(tint_group); drop(tint); drop(tint_group2); drop(tint2);
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap();
        for base in [0, 1024, 2048, 3072, 4096] { for row in 0..4 { for col in 0..4 { let offset = base + row * 256 + col * 4; let expected = if base == 4096 { [40, 96, 0, 128] } else { [32, 128, 0, 128] }; assert_eq!(&bytes[offset..offset+4], &expected); } } }
    });

#[apply(gpu_test!)]
static METAL_RUST_QUEUE_RENDER_STENCIL: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits().features(wgpu::Features::DEPTH32FLOAT_STENCIL8).skip(FailureCase::backend(Backends::all() - Backends::METAL)))
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl("struct Out { @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> }; @vertex fn vs(@builtin(vertex_index) i:u32, @builtin(instance_index) n:u32) -> Out { let p=array<vec2<f32>,3>(vec2(-1.,-1.),vec2(3.,-1.),vec2(-1.,3.)); var o:Out; o.pos=vec4(p[i],0.,1.); o.color=select(vec4(1.,0.,0.,1.),vec4(0.,1.,0.,1.),n==1u); return o; } @fragment fn fs(i:Out) -> @location(0) vec4<f32> { return i.color; }".into()) });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4096, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        for (case, format) in [wgpu::TextureFormat::Stencil8, wgpu::TextureFormat::Depth32FloatStencil8].into_iter().enumerate() {
            let color = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[], texture_binding_view_dimension: None });
            let ds = ctx.device.create_texture(&wgpu::TextureDescriptor { label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[], texture_binding_view_dimension: None });
            let view = color.create_view(&Default::default()); let ds_view = ds.create_view(&Default::default());
            let face = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Equal, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Keep };
            let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: Some(wgpu::DepthStencilState { format, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::Always), stencil: wgpu::StencilState { front: face, back: face, read_mask: 0xff, write_mask: 0xff }, bias: Default::default() }), multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })] }), multiview_mask: None, cache: None });
            let replace_face = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Always, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Replace };
            let writer = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor { label: None, layout: None, vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] }, primitive: Default::default(), depth_stencil: Some(wgpu::DepthStencilState { format, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::Always), stencil: wgpu::StencilState { front: replace_face, back: replace_face, read_mask: 0xff, write_mask: 0xff }, bias: Default::default() }), multisample: Default::default(), fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::empty() })] }), multiview_mask: None, cache: None });
            for pass_index in 0..2 {
                let before = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions();
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                { let attachments = [Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: if pass_index == 0 { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store } })];
                  let depth = (format == wgpu::TextureFormat::Depth32FloatStencil8).then_some(wgpu::Operations { load: if pass_index == 0 { wgpu::LoadOp::Clear(1.0) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store });
                  let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor { color_attachments: &attachments, depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &ds_view, depth_ops: depth, stencil_ops: Some(wgpu::Operations { load: if pass_index == 0 { wgpu::LoadOp::Clear(7) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store }) }), ..Default::default() });
                  if pass_index == 0 { pass.set_pipeline(&writer); pass.set_stencil_reference(9); pass.set_scissor_rect(0, 0, 2, 4); pass.draw(0..3, 0..1); pass.set_pipeline(&pipeline); pass.set_stencil_reference(9); pass.draw(0..3, 0..1); pass.set_stencil_reference(8); pass.set_scissor_rect(2, 0, 2, 4); pass.draw(0..3, 1..2); } else { pass.set_pipeline(&pipeline); pass.set_stencil_reference(9); pass.set_scissor_rect(0, 0, 2, 4); pass.draw(0..3, 1..2); pass.set_stencil_reference(7); pass.set_scissor_rect(2, 0, 2, 4); pass.draw(0..3, 1..2); }
                }
                ctx.queue.submit([encoder.finish()]).unwrap();
                let after = unsafe { ctx.queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap().metal4_render_submissions(); assert!(!metal4_available(&ctx.queue) || after > before, "stencil pass did not use Metal 4 ({format:?}, pass {pass_index})");
                let mut copy = ctx.device.create_command_encoder(&Default::default()); copy.copy_texture_to_buffer(color.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout { offset: (case * 2048 + pass_index * 1024) as u64, bytes_per_row: Some(256), rows_per_image: Some(4) } }, size); ctx.queue.submit([copy.finish()]).unwrap();
            }
        }
        readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); ctx.async_poll(wgpu::PollType::wait_indefinitely()).await.unwrap(); let bytes=readback.slice(..).get_mapped_range().unwrap();
        for case in 0..2 { for pass_index in 0..2 { for y in 0..4 { for x in 0..4 { let offset=case*2048+pass_index*1024+y*256+x*4; let expected=if pass_index==1 {[0,255,0,255]} else if x<2 {[255,0,0,255]} else {[0,0,0,255]}; assert_eq!(&bytes[offset..offset+4], &expected, "case {case}, pass {pass_index}, x {x}, y {y}"); } } } }
    });
