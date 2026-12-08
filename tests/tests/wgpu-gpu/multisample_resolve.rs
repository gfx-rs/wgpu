use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.extend([
        SRGB_RESOLVE_AVERAGES_LINEAR_VALUES,
        RESOLVE_IN_PASS_WITHOUT_DRAWS,
    ]);
}

const SHADER: &str = r#"
// Covers the whole target.
@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let pos = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(pos[i], 0.0, 1.0);
}

// Covers the top left half, so texels on the diagonal, such as (3, 0), have two
// of their four samples covered.
@vertex
fn vs_half(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let pos = array(vec2f(-1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0));
    return vec4f(pos[i], 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4f {
    return vec4f(1.0);
}
"#;

const SIZE: u32 = 4;

/// Draws white over black into a 4x multisampled texture, over all of it or its top
/// left half, and resolves it, either in the drawing pass or in a following pass that
/// only loads it. Returns resolved texel (3, 0), assuming 4 bytes per texel.
async fn draw_and_resolve(
    ctx: &wgpu_test::TestingContext,
    format: wgpu::TextureFormat,
    half: bool,
    separate_resolve_pass: bool,
) -> [u8; 4] {
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
    let pipeline = ctx
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(if half { "vs_half" } else { "vs_full" }),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 4,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
    let texture = |sample_count, usage| {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let multisampled =
        texture(4, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
    let resolved = texture(
        1,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    let resolved_view = resolved.create_view(&Default::default());
    let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256 * SIZE as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &multisampled,
                depth_slice: None,
                resolve_target: (!separate_resolve_pass).then_some(&resolved_view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    if separate_resolve_pass {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &multisampled,
                depth_slice: None,
                resolve_target: Some(&resolved_view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Discard,
                },
            })],
            ..Default::default()
        });
    }
    encoder.copy_texture_to_buffer(
        resolved.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        resolved.size(),
    );
    ctx.queue.submit([encoder.finish()]);

    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, Result::unwrap);
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    let data = readback.slice(..).get_mapped_range().unwrap();
    let texel = 4 * (SIZE as usize - 1);
    [
        data[texel],
        data[texel + 1],
        data[texel + 2],
        data[texel + 3],
    ]
}

/// An sRGB resolve averages linear values: half white, half black resolves to
/// linear 0.5, which encodes as 188.
#[apply(gpu_test!)]
static SRGB_RESOLVE_AVERAGES_LINEAR_VALUES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default())
    .run_async(|ctx| async move {
        for separate_resolve_pass in [false, true] {
            let texel = draw_and_resolve(
                &ctx,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                true,
                separate_resolve_pass,
            )
            .await;
            for channel in &texel[..3] {
                assert!(
                    (186..=190).contains(channel),
                    "separate pass {separate_resolve_pass}: {texel:?}"
                );
            }
        }
    });

/// A render pass that only loads a multisampled attachment still resolves it.
#[apply(gpu_test!)]
static RESOLVE_IN_PASS_WITHOUT_DRAWS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            // WebGL resolves nothing into a `Bgra8Unorm` target here.
            .expect_fail(FailureCase::webgl2().panic("Bgra8Unorm")),
    )
    .run_async(|ctx| async move {
        for format in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8Unorm,
        ] {
            let texel = draw_and_resolve(&ctx, format, false, true).await;
            assert_eq!(texel, [255; 4], "{format:?}");
        }
    });
