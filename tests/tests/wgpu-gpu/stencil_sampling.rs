use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.push(SAMPLE_STENCIL_ASPECT);
}

const SHADER: &str = r#"
@vertex
fn vs(@builtin(instance_index) x: u32, @builtin(vertex_index) y: u32) -> @builtin(position) vec4f {
    let coord = (vec2f(f32(x), f32(y)) + 0.5) / 3.0;
    return vec4f(coord * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs() {}

@group(0) @binding(0) var stencil: texture_2d<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32, 9>;

@compute @workgroup_size(1)
fn read() {
    for (var y = 0u; y < 3u; y++) {
        for (var x = 0u; x < 3u; x++) {
            out[y * 3u + x] = textureLoad(stencil, vec2u(x, y), 0).r;
        }
    }
}
"#;

/// Reads the stencil aspect of a texture that can't be copied from, after
/// drawing stencil values 1, 2 and 3 into its columns.
#[apply(gpu_test!)]
static SAMPLE_STENCIL_ASPECT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            // The GL backend reads zero from the stencil aspect of a combined
            // depth-stencil texture.
            .expect_fail(FailureCase::backend(wgpu::Backends::GL).panic("Depth24PlusStencil8")),
    )
    .run_async(|ctx| async move {
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            });
        let read_pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("read"),
                compilation_options: Default::default(),
                cache: None,
            });

        for format in [
            wgpu::TextureFormat::Stencil8,
            wgpu::TextureFormat::Depth24PlusStencil8,
        ] {
            let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 3,
                    height: 3,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let stencil_face = wgpu::StencilFaceState {
                compare: wgpu::CompareFunction::Always,
                fail_op: wgpu::StencilOperation::Keep,
                depth_fail_op: wgpu::StencilOperation::Keep,
                pass_op: wgpu::StencilOperation::Replace,
            };
            let draw_pipeline =
                ctx.device
                    .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: None,
                        layout: None,
                        vertex: wgpu::VertexState {
                            module: &module,
                            entry_point: Some("vs"),
                            compilation_options: Default::default(),
                            buffers: &[],
                        },
                        primitive: wgpu::PrimitiveState {
                            topology: wgpu::PrimitiveTopology::PointList,
                            ..Default::default()
                        },
                        depth_stencil: Some(wgpu::DepthStencilState {
                            format,
                            depth_write_enabled: Some(false),
                            depth_compare: Some(wgpu::CompareFunction::Always),
                            stencil: wgpu::StencilState {
                                front: stencil_face,
                                back: stencil_face,
                                read_mask: 0xff,
                                write_mask: 0xff,
                            },
                            bias: Default::default(),
                        }),
                        multisample: Default::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &module,
                            entry_point: Some("fs"),
                            compilation_options: Default::default(),
                            targets: &[],
                        }),
                        multiview_mask: None,
                        cache: None,
                    });

            let out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 36,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 36,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let stencil_view = texture.create_view(&wgpu::TextureViewDescriptor {
                aspect: wgpu::TextureAspect::StencilOnly,
                ..Default::default()
            });
            let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &read_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&stencil_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: out.as_entire_binding(),
                    },
                ],
            });

            let depth_ops = format.has_depth_aspect().then_some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.0),
                store: wgpu::StoreOp::Store,
            });
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &texture.create_view(&Default::default()),
                        depth_ops,
                        stencil_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0),
                            store: wgpu::StoreOp::Store,
                        }),
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&draw_pipeline);
                for x in 0..3 {
                    pass.set_stencil_reference(x + 1);
                    pass.draw(0..3, x..x + 1);
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&read_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, 36);
            ctx.queue.submit([encoder.finish()]);

            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, Result::unwrap);
            ctx.async_poll(wgpu::PollType::wait_indefinitely())
                .await
                .unwrap();
            let data = readback.slice(..).get_mapped_range().unwrap();
            let result: &[u32] = bytemuck::cast_slice(&data);
            assert_eq!(result, &[1, 2, 3, 1, 2, 3, 1, 2, 3], "{format:?}");
        }
    });
