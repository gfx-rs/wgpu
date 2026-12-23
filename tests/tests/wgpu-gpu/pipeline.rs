use wgpu_test::{
    apply, fail, gpu_test, valid, GpuTestConfiguration, GpuTestInitializer, TestParameters,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        COMPUTE_PIPELINE_DEFAULT_LAYOUT_BAD_MODULE,
        COMPUTE_PIPELINE_DEFAULT_LAYOUT_BAD_BGL_INDEX,
        COMPUTE_PIPELINE_QUERY_SUBGROUP_SIZE_ENABLED,
        COMPUTE_PIPELINE_QUERY_SUBGROUP_SIZE_DISABLED,
        COMPUTE_PIPELINE_QUERY_SUBGROUP_SIZE_VERIFY,
        RENDER_PIPELINE_DEFAULT_LAYOUT_BAD_MODULE,
        RENDER_PIPELINE_DEFAULT_LAYOUT_BAD_BGL_INDEX,
        NO_TARGETLESS_RENDER,
        DEPTH_BIAS_CLAMP,
        RENDER_PIPELINE_ASYNC_RESOLVES_A_USABLE_PIPELINE,
        RENDER_PIPELINE_ASYNC_REPORTS_AN_INVALID_DESCRIPTOR_THROUGH_THE_FUTURE,
        COMPUTE_PIPELINE_ASYNC_REPORTS_AN_INVALID_DESCRIPTOR_THROUGH_THE_FUTURE,
        COMPUTE_PIPELINE_ASYNC_RESOLVES_A_USABLE_PIPELINE,
        PIPELINE_ASYNC_AFTER_DEVICE_DESTROY_RESOLVES_TO_AN_INVALID_PIPELINE,
    ]);
}

const INVALID_SHADER_DESC: wgpu::ShaderModuleDescriptor = wgpu::ShaderModuleDescriptor {
    label: Some("invalid shader"),
    source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed("not valid wgsl")),
};

const TRIVIAL_COMPUTE_SHADER_DESC: wgpu::ShaderModuleDescriptor = wgpu::ShaderModuleDescriptor {
    label: Some("trivial compute shader"),
    source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
        "@compute @workgroup_size(1) fn main() {}",
    )),
};

const TRIVIAL_VERTEX_SHADER_DESC: wgpu::ShaderModuleDescriptor = wgpu::ShaderModuleDescriptor {
    label: Some("trivial vertex shader"),
    source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
        "@vertex fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0); }",
    )),
};

const TRIVIAL_FRAGMENT_SHADER_DESC: wgpu::ShaderModuleDescriptor = wgpu::ShaderModuleDescriptor {
    label: Some("trivial fragment shader"),
    source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
        "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(0); }",
    )),
};

// Create an invalid shader and a compute pipeline that uses it
// with a default bindgroup layout, and then ask for that layout.
// Validation should fail, but wgpu should not panic.
#[apply(gpu_test!)]
static COMPUTE_PIPELINE_DEFAULT_LAYOUT_BAD_MODULE: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(TestParameters::default().enable_noop())
        .run_sync(|ctx| {
            fail(
                &ctx.device,
                || {
                    let module = ctx.device.create_shader_module(INVALID_SHADER_DESC);

                    let pipeline =
                        ctx.device
                            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                                label: Some("compute pipeline"),
                                layout: None,
                                module: &module,
                                entry_point: Some("doesn't exist"),
                                compilation_options: Default::default(),
                                cache: None,
                            });

                    // https://github.com/gfx-rs/wgpu/issues/4167 this used to panic
                    pipeline.get_bind_group_layout(0);
                },
                Some("Shader 'invalid shader' parsing error"),
            );
        });

#[apply(gpu_test!)]
static COMPUTE_PIPELINE_DEFAULT_LAYOUT_BAD_BGL_INDEX: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            TestParameters::default()
                .test_features_limits()
                .enable_noop(),
        )
        .run_sync(|ctx| {
            fail(
                &ctx.device,
                || {
                    let module = ctx.device.create_shader_module(TRIVIAL_COMPUTE_SHADER_DESC);

                    let pipeline =
                        ctx.device
                            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                                label: Some("compute pipeline"),
                                layout: None,
                                module: &module,
                                entry_point: Some("main"),
                                compilation_options: Default::default(),
                                cache: None,
                            });

                    pipeline.get_bind_group_layout(u32::MAX);
                },
                Some("Bind group layout index 4294967295 is greater than the device's configured `max_bind_groups` limit"),
            );
        });

fn create_trivial_compute_pipeline(ctx: &wgpu_test::TestingContext) -> wgpu::ComputePipeline {
    let module = ctx.device.create_shader_module(TRIVIAL_COMPUTE_SHADER_DESC);
    ctx.device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("compute pipeline"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
}

#[apply(gpu_test!)]
static COMPUTE_PIPELINE_QUERY_SUBGROUP_SIZE_ENABLED: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            TestParameters::default()
                .downlevel_flags(wgpu::DownlevelFlags::COMPUTE_SHADERS)
                .limits(wgpu::Limits::downlevel_defaults())
                .features(wgpu::Features::COMPUTE_PIPELINE_SUBGROUP_SIZE),
        )
        .run_sync(|ctx| {
            valid(&ctx.device, || {
                let pipeline = create_trivial_compute_pipeline(&ctx);
                assert!(pipeline.get_subgroup_size().is_some());
            });
        });

#[apply(gpu_test!)]
static COMPUTE_PIPELINE_QUERY_SUBGROUP_SIZE_DISABLED: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            TestParameters::default()
                .downlevel_flags(wgpu::DownlevelFlags::COMPUTE_SHADERS)
                .limits(wgpu::Limits::downlevel_defaults())
                .enable_noop(),
        )
        .run_sync(|ctx| {
            valid(&ctx.device, || {
                let pipeline = create_trivial_compute_pipeline(&ctx);
                assert_eq!(pipeline.get_subgroup_size(), None);
            });
        });

// Verify that `ComputePipeline::get_subgroup_size` returns the same value we get from the builtin `subgroup_size`.
// For this we need "the whole thing":
// setup and run a compute pass where we write the value of the builtin to a buffer, copy, readback, and compare.
#[apply(gpu_test!)]
static COMPUTE_PIPELINE_QUERY_SUBGROUP_SIZE_VERIFY: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            TestParameters::default()
                .limits(wgpu::Limits::downlevel_defaults())
                .features(
                    wgpu::Features::SUBGROUP | wgpu::Features::COMPUTE_PIPELINE_SUBGROUP_SIZE,
                ),
        )
        .run_async(|ctx| async move {
            let device = &ctx.device;
            let queue = &ctx.queue;

            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });

            let shader = "
            @group(0) @binding(0) var<storage, read_write> out: u32;
            @compute @workgroup_size(1)
            fn main(@builtin(subgroup_size) subgroup_size: u32) {
                out = subgroup_size;
            }";

            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(shader.into()),
            });

            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&pl),
                entry_point: Some("main"),
                compilation_options: Default::default(),
                module: &module,
                cache: None,
            });

            let subgroup_size = pipeline
                .get_subgroup_size()
                .expect("COMPUTE_PIPELINE_SUBGROUP_SIZE is enabled");

            let out = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(out.as_entire_buffer_binding()),
                }],
            });

            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_bind_group(0, &bg, &[]);
                pass.set_pipeline(&pipeline);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, 4);
            queue.submit(Some(encoder.finish()));

            readback.slice(..).map_async(wgpu::MapMode::Read, |_| ());
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();

            assert_eq!(
                &*readback.slice(..).get_mapped_range().unwrap(),
                &subgroup_size.to_le_bytes()
            );
        });

#[apply(gpu_test!)]
static RENDER_PIPELINE_DEFAULT_LAYOUT_BAD_MODULE: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(TestParameters::default().enable_noop())
        .run_sync(|ctx| {
            fail(
                &ctx.device,
                || {
                    let module = ctx.device.create_shader_module(INVALID_SHADER_DESC);

                    let pipeline =
                        ctx.device
                            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                                label: Some("render pipeline"),
                                layout: None,
                                vertex: wgpu::VertexState {
                                    module: &module,
                                    entry_point: Some("doesn't exist"),
                                    compilation_options: Default::default(),
                                    buffers: &[],
                                },
                                primitive: Default::default(),
                                depth_stencil: None,
                                multisample: Default::default(),
                                fragment: None,
                                multiview_mask: None,
                                cache: None,
                            });

                    pipeline.get_bind_group_layout(0);
                },
                Some("Shader 'invalid shader' parsing error"),
            );
        });

#[apply(gpu_test!)]
static RENDER_PIPELINE_DEFAULT_LAYOUT_BAD_BGL_INDEX: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            TestParameters::default()
                .test_features_limits()
                .enable_noop(),
        )
        .run_sync(|ctx| {
            fail(
                &ctx.device,
                || {
                    let vs_module = ctx.device.create_shader_module(TRIVIAL_VERTEX_SHADER_DESC);
                    let fs_module = ctx
                        .device
                        .create_shader_module(TRIVIAL_FRAGMENT_SHADER_DESC);

                    let pipeline =
                        ctx.device
                            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                                label: Some("render pipeline"),
                                layout: None,
                                vertex: wgpu::VertexState {
                                    module: &vs_module,
                                    entry_point: Some("main"),
                                    compilation_options: Default::default(),
                                    buffers: &[],
                                },
                                primitive: Default::default(),
                                depth_stencil: None,
                                multisample: Default::default(),
                                fragment: Some(wgpu::FragmentState {
                                    module: &fs_module,
                                    entry_point: Some("main"),
                                    compilation_options: Default::default(),
                                    targets: &[Some(wgpu::ColorTargetState {
                                        format: wgpu::TextureFormat::Rgba8Unorm,
                                        blend: None,
                                        write_mask: wgpu::ColorWrites::ALL,
                                    })],
                                }),
                                multiview_mask: None,
                                cache: None,
                            });

                    pipeline.get_bind_group_layout(u32::MAX);
                },
                Some("Bind group layout index 4294967295 is greater than the device's configured `max_bind_groups` limit"),
            );
        });

#[apply(gpu_test!)]
static NO_TARGETLESS_RENDER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_sync(|ctx| {
        fail(
            &ctx.device,
            || {
                // Testing multisampling is important, because some backends don't behave well if one
                // tries to compile code in an unsupported multisample count. Failing to validate here
                // has historically resulted in requesting the back end to compile code.
                for power_of_two in [1, 2, 4, 8, 16, 32, 64] {
                    let _ = ctx
                        .device
                        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                            label: None,
                            layout: None,
                            vertex: wgpu::VertexState {
                                module: &ctx
                                    .device
                                    .create_shader_module(TRIVIAL_VERTEX_SHADER_DESC),
                                entry_point: Some("main"),
                                compilation_options: Default::default(),
                                buffers: &[],
                            },
                            primitive: Default::default(),
                            depth_stencil: None,
                            multisample: wgpu::MultisampleState {
                                count: power_of_two,
                                ..Default::default()
                            },
                            fragment: None,
                            multiview_mask: None,
                            cache: None,
                        });
                }
            },
            Some(concat!(
                "At least one color attachment or depth-stencil attachment was expected, ",
                "but no render target for the pipeline was specified."
            )),
        )
    });

// A non-zero depth bias clamp needs Vulkan's `depthBiasClamp` feature enabled on the device.
#[apply(gpu_test!)]
static DEPTH_BIAS_CLAMP: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().downlevel_flags(wgpu::DownlevelFlags::DEPTH_BIAS_CLAMP))
    .run_sync(|ctx| {
        let _ = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: wgpu::VertexState {
                    module: &ctx.device.create_shader_module(TRIVIAL_VERTEX_SHADER_DESC),
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 1,
                        slope_scale: 1.0,
                        clamp: 0.01,
                    },
                }),
                multisample: Default::default(),
                fragment: None,
                multiview_mask: None,
                cache: None,
            });
    });

// A pipeline awaited from `create_render_pipeline_async` must be usable for drawing: on the
// backends without an asynchronous form the future is already resolved, and on WebGPU it
// resolves with the pipeline `createRenderPipelineAsync()` compiled.
#[apply(gpu_test!)]
static RENDER_PIPELINE_ASYNC_RESOLVES_A_USABLE_PIPELINE: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(TestParameters::default().enable_noop())
        .run_async(|ctx| async move {
            let vs_module = ctx.device.create_shader_module(TRIVIAL_VERTEX_SHADER_DESC);
            let fs_module = ctx
                .device
                .create_shader_module(TRIVIAL_FRAGMENT_SHADER_DESC);

            let pipeline = ctx
                .device
                .create_render_pipeline_async(&wgpu::RenderPipelineDescriptor {
                    label: Some("async render pipeline"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &vs_module,
                        entry_point: Some("main"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &fs_module,
                        entry_point: Some("main"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
                .await
                .expect("async render pipeline creation failed");

            let target = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("async render pipeline target"),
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
            let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("async render pipeline pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations::default(),
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(&pipeline);
                pass.draw(0..3, 0..1);
            }
            ctx.queue.submit([encoder.finish()]);

            ctx.async_poll(wgpu::PollType::wait_indefinitely())
                .await
                .unwrap();
        });

// An invalid descriptor is reported through the future only: WebGPU rejects the promise,
// and wgpu-core returns the error instead of raising it on the device. Reporting through
// the error scope as well would make the caller handle the same failure twice.
#[apply(gpu_test!)]
static RENDER_PIPELINE_ASYNC_REPORTS_AN_INVALID_DESCRIPTOR_THROUGH_THE_FUTURE:
    GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_async(|ctx| async move {
        let vs_module = ctx.device.create_shader_module(TRIVIAL_VERTEX_SHADER_DESC);

        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        // Neither color targets nor a depth-stencil attachment: the pipeline has
        // nothing to render to.
        let pipeline = ctx
            .device
            .create_render_pipeline_async(&wgpu::RenderPipelineDescriptor {
                label: Some("targetless async render pipeline"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &vs_module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: None,
                multiview_mask: None,
                cache: None,
            });
        // Pop before awaiting: the guard is neither `Send` nor `Sync`.
        let scope_result = scope.pop();

        let from_future = pipeline.await.err();
        let from_scope = scope_result.await;

        assert!(
            matches!(from_future, Some(wgpu::Error::Validation { .. })),
            "expected a validation error from the future, got {from_future:?}"
        );
        assert!(
            from_scope.is_none(),
            "expected the error scope to stay empty, got {from_scope:?}"
        );
    });

// The compute counterpart of the test above: a vertex entry point can't be used for a
// compute pipeline.
#[apply(gpu_test!)]
static COMPUTE_PIPELINE_ASYNC_REPORTS_AN_INVALID_DESCRIPTOR_THROUGH_THE_FUTURE:
    GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_async(|ctx| async move {
        let vs_module = ctx.device.create_shader_module(TRIVIAL_VERTEX_SHADER_DESC);

        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = ctx
            .device
            .create_compute_pipeline_async(&wgpu::ComputePipelineDescriptor {
                label: Some("vertex entry point async compute pipeline"),
                layout: None,
                module: &vs_module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let scope_result = scope.pop();

        let from_future = pipeline.await.err();
        let from_scope = scope_result.await;

        assert!(
            matches!(from_future, Some(wgpu::Error::Validation { .. })),
            "expected a validation error from the future, got {from_future:?}"
        );
        assert!(
            from_scope.is_none(),
            "expected the error scope to stay empty, got {from_scope:?}"
        );
    });

// The compute counterpart of `RENDER_PIPELINE_ASYNC_RESOLVES_A_USABLE_PIPELINE`.
#[apply(gpu_test!)]
static COMPUTE_PIPELINE_ASYNC_RESOLVES_A_USABLE_PIPELINE: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            TestParameters::default()
                .downlevel_flags(wgpu::DownlevelFlags::COMPUTE_SHADERS)
                .limits(wgpu::Limits::downlevel_defaults())
                .enable_noop(),
        )
        .run_async(|ctx| async move {
            let module = ctx.device.create_shader_module(TRIVIAL_COMPUTE_SHADER_DESC);

            let pipeline = ctx
                .device
                .create_compute_pipeline_async(&wgpu::ComputePipelineDescriptor {
                    label: Some("async compute pipeline"),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
                .await
                .expect("async compute pipeline creation failed");

            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipeline);
                pass.dispatch_workgroups(1, 1, 1);
            }
            ctx.queue.submit([encoder.finish()]);

            ctx.async_poll(wgpu::PollType::wait_indefinitely())
                .await
                .unwrap();
        });

// Once the device is lost, the specification resolves the promise with an invalid pipeline
// instead of rejecting it, even for a descriptor that would otherwise fail validation.
#[apply(gpu_test!)]
static PIPELINE_ASYNC_AFTER_DEVICE_DESTROY_RESOLVES_TO_AN_INVALID_PIPELINE: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(TestParameters::default().enable_noop())
        .run_async(|ctx| async move {
            let vs_module = ctx.device.create_shader_module(TRIVIAL_VERTEX_SHADER_DESC);

            ctx.device.destroy();

            let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            // The same targetless descriptor as above, and a vertex entry point for compute.
            let render_pipeline =
                ctx.device
                    .create_render_pipeline_async(&wgpu::RenderPipelineDescriptor {
                        label: Some("targetless async render pipeline"),
                        layout: None,
                        vertex: wgpu::VertexState {
                            module: &vs_module,
                            entry_point: Some("main"),
                            compilation_options: Default::default(),
                            buffers: &[],
                        },
                        primitive: Default::default(),
                        depth_stencil: None,
                        multisample: Default::default(),
                        fragment: None,
                        multiview_mask: None,
                        cache: None,
                    });
            let compute_pipeline =
                ctx.device
                    .create_compute_pipeline_async(&wgpu::ComputePipelineDescriptor {
                        label: Some("vertex entry point async compute pipeline"),
                        layout: None,
                        module: &vs_module,
                        entry_point: Some("main"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
            let scope_result = scope.pop();

            let render_result = render_pipeline.await;
            let compute_result = compute_pipeline.await;
            let from_scope = scope_result.await;

            assert!(
                render_result.is_ok(),
                "expected an invalid render pipeline, got {:?}",
                render_result.err()
            );
            assert!(
                compute_result.is_ok(),
                "expected an invalid compute pipeline, got {:?}",
                compute_result.err()
            );
            assert!(
                from_scope.is_none(),
                "expected the error scope to stay empty, got {from_scope:?}"
            );
        });
