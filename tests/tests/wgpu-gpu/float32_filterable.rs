//! Tests for FLOAT32_FILTERABLE feature.

use wgpu::util::DeviceExt as _;
use wgpu_test::{
    apply, fail, gpu_test, image::ReadbackBuffers, GpuTestConfiguration, GpuTestInitializer,
    TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        FLOAT32_FILTERABLE_WITHOUT_FEATURE,
        FLOAT32_FILTERABLE_WITH_FEATURE,
        DESKTOP_GL_FLOAT_FORMATS,
        RENDER_AND_FILTER_FLOAT_FORMATS,
    ]);
}

fn create_texture_binding(device: &wgpu::Device, format: wgpu::TextureFormat, filterable: bool) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 256,
            height: 256,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                multisampled: false,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        }],
    });

    let _bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&view),
        }],
    });
}

#[apply(gpu_test!)]
static FLOAT32_FILTERABLE_WITHOUT_FEATURE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_sync(|ctx| {
        let device = &ctx.device;
        // Unorm textures are always filterable
        create_texture_binding(device, wgpu::TextureFormat::R8Unorm, true);
        create_texture_binding(device, wgpu::TextureFormat::R8Unorm, false);
        // As are float16 textures
        create_texture_binding(device, wgpu::TextureFormat::R16Float, true);
        create_texture_binding(device, wgpu::TextureFormat::R16Float, false);
        // Float 32 textures can be used as non-filterable only
        create_texture_binding(device, wgpu::TextureFormat::R32Float, false);
        // This is supposed to fail, since we have not activated the feature
        fail(
            &ctx.device,
            || {
                create_texture_binding(device, wgpu::TextureFormat::R32Float, true);
            },
            Some(concat!(
                "texture binding 0 expects sample type float { filterable: true }, ",
                "but was given a view with format r32float ",
                "(sample type float { filterable: false })"
            )),
        );
    });

#[apply(gpu_test!)]
static FLOAT32_FILTERABLE_WITH_FEATURE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::FLOAT32_FILTERABLE)
            .enable_noop(),
    )
    .run_sync(|ctx| {
        let device = &ctx.device;
        // With the feature enabled, it does work!
        create_texture_binding(device, wgpu::TextureFormat::R32Float, true);
        create_texture_binding(device, wgpu::TextureFormat::Rg32Float, true);
        create_texture_binding(device, wgpu::TextureFormat::Rgba32Float, true);
    });

/// Desktop GL renders to and filters every float format, whichever extensions it lists.
#[apply(gpu_test!)]
static DESKTOP_GL_FLOAT_FORMATS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default())
    .run_sync(|ctx| {
        let info = ctx.adapter.get_info();
        if info.backend != wgpu::Backend::Gl
            || info.driver_info.contains("OpenGL ES")
            || info.driver_info.contains("WebGL")
        {
            return;
        }

        assert!(ctx
            .adapter
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE));
        for format in [
            wgpu::TextureFormat::R16Float,
            wgpu::TextureFormat::Rg16Float,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::R32Float,
            wgpu::TextureFormat::Rg32Float,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureFormat::Rg11b10Ufloat,
        ] {
            let features = ctx.adapter.get_texture_format_features(format);
            assert!(
                features
                    .allowed_usages
                    .contains(wgpu::TextureUsages::RENDER_ATTACHMENT),
                "{format:?} is not renderable"
            );
            assert!(
                features
                    .flags
                    .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE),
                "{format:?} is not filterable"
            );
        }
    });

/// Every float format the adapter reports as renderable takes the average of two texels, which the
/// sampler computes.
#[apply(gpu_test!)]
static RENDER_AND_FILTER_FLOAT_FORMATS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(
                wgpu::Features::FLOAT32_FILTERABLE
                    | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
            )
            .limits(wgpu::Limits::downlevel_webgl2_defaults()),
    )
    .run_async(|ctx| async move {
        // The bytes of 1.0 and 0.5 in every channel.
        let float16 = |channels| [0x3C00_u16, 0x3800].map(|v| v.to_ne_bytes().repeat(channels));
        let float32 = |channels| [1.0_f32, 0.5].map(|v| v.to_ne_bytes().repeat(channels));
        // Exponents above 6, 6 and 5 bits of mantissa.
        let rg11b10 = [15_u32, 14].map(|e| (e << 6 | e << 17 | e << 27).to_ne_bytes().to_vec());

        for (format, [one, half]) in [
            (wgpu::TextureFormat::R16Float, float16(1)),
            (wgpu::TextureFormat::Rg16Float, float16(2)),
            (wgpu::TextureFormat::Rgba16Float, float16(4)),
            (wgpu::TextureFormat::R32Float, float32(1)),
            (wgpu::TextureFormat::Rg32Float, float32(2)),
            (wgpu::TextureFormat::Rgba32Float, float32(4)),
            (wgpu::TextureFormat::Rg11b10Ufloat, rg11b10),
        ] {
            if ctx
                .adapter
                .get_texture_format_features(format)
                .allowed_usages
                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
            {
                render_and_filter(&ctx, format, &one, &half).await;
            }
        }
    });

/// Samples halfway between a texel of zeros and one of ones, and expects `half`.
async fn render_and_filter(
    ctx: &TestingContext,
    format: wgpu::TextureFormat,
    one: &[u8],
    half: &[u8],
) {
    let size = |width| wgpu::Extent3d {
        width,
        height: 1,
        depth_or_array_layers: 1,
    };
    let descriptor = |width, usage| wgpu::TextureDescriptor {
        label: None,
        size: size(width),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };
    let source = ctx.device.create_texture_with_data(
        &ctx.queue,
        &descriptor(2, wgpu::TextureUsages::TEXTURE_BINDING),
        wgpu::util::TextureDataOrder::LayerMajor,
        &[&vec![0; one.len()], one].concat(),
    );
    let target = ctx.device.create_texture(&descriptor(
        1,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    ));
    let sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "
                @group(0) @binding(0) var source: texture_2d<f32>;
                @group(0) @binding(1) var source_sampler: sampler;

                @vertex
                fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                    let uv = vec2f(vec2u(index << 1u, index) & vec2u(2u));
                    return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
                }

                @fragment
                fn fs_main() -> @location(0) vec4f {
                    return textureSampleLevel(source, source_sampler, vec2f(0.5), 0.0);
                }
                "
                .into(),
            ),
        });
    let pipeline = ctx
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(
                    &source.create_view(&Default::default()),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });

    let readback = ReadbackBuffers::new(&ctx.device, &target);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.create_view(&Default::default()),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations::default(),
            })],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    readback.copy_from(&ctx.device, &mut encoder, &target);
    ctx.queue.submit([encoder.finish()]);
    readback.assert_buffer_contents(ctx, half).await;
}
