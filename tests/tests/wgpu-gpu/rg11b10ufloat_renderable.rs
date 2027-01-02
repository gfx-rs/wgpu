//! Tests for `RG11B10UFLOAT_RENDERABLE` feature.

use wgpu::{TextureFormatFeatureFlags, TextureUsages};
use wgpu_test::{
    apply, gpu_test, image::ReadbackBuffers, FailureCase, GpuTestConfiguration, GpuTestInitializer,
    TestParameters, TestingContext,
};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg11b10Ufloat;

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        RG11B10UFLOAT_RENDERABLE_REPORTED_ON_GL,
        RG11B10UFLOAT_RENDER_BLEND_RESOLVE,
    ]);
}

/// GL reports the feature exactly when it reports the format capabilities the feature promises.
#[apply(gpu_test!)]
static RG11B10UFLOAT_RENDERABLE_REPORTED_ON_GL: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default())
    .run_sync(|ctx| {
        if ctx.adapter.get_info().backend != wgpu::Backend::Gl {
            return;
        }

        let format_features = ctx.adapter.get_texture_format_features(FORMAT);
        let renderable = format_features
            .allowed_usages
            .contains(TextureUsages::RENDER_ATTACHMENT)
            && format_features.flags.contains(
                TextureFormatFeatureFlags::BLENDABLE
                    | TextureFormatFeatureFlags::MULTISAMPLE_X4
                    | TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE,
            );
        assert_eq!(
            ctx.adapter
                .features()
                .contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE),
            renderable,
            "{format_features:?}"
        );
    });

#[apply(gpu_test!)]
static RG11B10UFLOAT_RENDER_BLEND_RESOLVE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::RG11B10UFLOAT_RENDERABLE)
            // Exposed by https://github.com/gfx-rs/wgpu/pull/11225
            .expect_fail(
                FailureCase::backend(wgpu::Backends::DX12)
                    .validation_error("RENDER_TARGET_OR_DEPTH_STENCIL_RESOUCE_NOT_INITIALIZED"),
            ),
    )
    .run_async(render_blend_resolve);

/// Adds a color twice in a multisampled target, resolves it, and writes half of the sum to an
/// `Rgba8Unorm` texture, which every GL can read back.
async fn render_blend_resolve(ctx: TestingContext) {
    let texture = |format, sample_count, usage| {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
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
    let multisampled = texture(FORMAT, 4, TextureUsages::RENDER_ATTACHMENT);
    let resolved = texture(
        FORMAT,
        1,
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
    );
    let output = texture(
        wgpu::TextureFormat::Rgba8Unorm,
        1,
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
    );

    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });
    let pipeline = |fs_main, format, blend, sample_count| {
        ctx.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs_main),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
    };
    let add = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    let blend_pipeline = pipeline(
        "fs_add",
        FORMAT,
        Some(wgpu::BlendState {
            color: add,
            alpha: add,
        }),
        4,
    );
    let halve_pipeline = pipeline("fs_halve", wgpu::TextureFormat::Rgba8Unorm, None, 1);

    let multisampled = multisampled.create_view(&Default::default());
    let resolved = resolved.create_view(&Default::default());
    let output_view = output.create_view(&Default::default());
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &halve_pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&resolved),
        }],
    });

    let readback = ReadbackBuffers::new(&ctx.device, &output);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    for (view, resolve_target, pipeline, bind_group, instances) in [
        (&multisampled, Some(&resolved), &blend_pipeline, None, 0..2),
        (&output_view, None, &halve_pipeline, Some(&bind_group), 0..1),
    ] {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations::default(),
            })],
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        if bind_group.is_some() {
            pass.set_bind_group(0, bind_group, &[]);
        }
        pass.draw(0..3, instances);
    }
    readback.copy_from(&ctx.device, &mut encoder, &output);
    ctx.queue.submit([encoder.finish()]);

    readback
        .assert_buffer_contents_imprecise(&ctx, &[191, 96, 48, 255].repeat(16), 1)
        .await;
}

const SHADER_SRC: &str = "
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let uv = vec2f(vec2u(index << 1u, index) & vec2u(2u));
    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_add() -> @location(0) vec4f {
    return vec4f(0.75, 0.375, 0.1875, 1.0);
}

@group(0) @binding(0) var resolved: texture_2d<f32>;

@fragment
fn fs_halve(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return vec4f(textureLoad(resolved, vec2u(position.xy), 0).rgb * 0.5, 1.0);
}
";
