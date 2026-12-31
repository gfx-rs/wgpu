//! Tests that the state a pipeline sets does not reach the passes after it.

use wgpu_test::{
    apply, gpu_test, image::ReadbackBuffers, FailureCase, GpuTestConfiguration, GpuTestInitializer,
    TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(PASS_AFTER_LINES_AND_CLIP_DISTANCES);
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// The format is sRGB as `MESA_I915_SRGB_SHADER_CLEAR` turns its clears into draws.
#[apply(gpu_test!)]
static PASS_AFTER_LINES_AND_CLIP_DISTANCES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::CLIP_DISTANCES | wgpu::Features::POLYGON_MODE_LINE)
            // https://github.com/gfx-rs/wgpu/issues/9184
            .skip(FailureCase::molten_vk()),
    )
    .run_async(|ctx| async move {
        let clipped_lines = create_pipeline(
            &ctx,
            wgpu::PolygonMode::Line,
            "
            enable clip_distances;

            struct VertexOutput {
                @builtin(position) position: vec4f,
                @builtin(clip_distances) clip_distances: array<f32, 2>,
            }

            @vertex
            fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
                return VertexOutput(covering_triangle(index), array(-1.0, -1.0));
            }
            ",
        );
        let filled = create_pipeline(
            &ctx,
            wgpu::PolygonMode::Fill,
            "
            @vertex
            fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                return covering_triangle(index);
            }
            ",
        );

        // Each pass covers the target in white, one with its clear and one with its draw.
        for (clear, pipeline) in [
            (wgpu::Color::WHITE, None),
            (wgpu::Color::TRANSPARENT, Some(&filled)),
        ] {
            let target = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            for (clear, pipeline) in [
                (wgpu::Color::TRANSPARENT, Some(&clipped_lines)),
                (clear, pipeline),
            ] {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target.create_view(&Default::default()),
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                if let Some(pipeline) = pipeline {
                    pass.set_pipeline(pipeline);
                    pass.draw(0..3, 0..1);
                }
            }
            let readback = ReadbackBuffers::new(&ctx.device, &target);
            readback.copy_from(&ctx.device, &mut encoder, &target);
            ctx.queue.submit([encoder.finish()]);
            readback
                .assert_buffer_contents(&ctx, &[255; 4 * 4 * 4])
                .await;
        }
    });

fn create_pipeline(
    ctx: &TestingContext,
    polygon_mode: wgpu::PolygonMode,
    vertex_source: &str,
) -> wgpu::RenderPipeline {
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "
                    {vertex_source}

                    fn covering_triangle(index: u32) -> vec4f {{
                        let uv = vec2f(vec2u(index << 1u, index) & vec2u(2u));
                        return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
                    }}

                    @fragment
                    fn fs_main() -> @location(0) vec4f {{
                        return vec4f(1.0);
                    }}
                    "
                )
                .into(),
            ),
        });
    ctx.device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                polygon_mode,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        })
}
