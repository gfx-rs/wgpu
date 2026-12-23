//! Copies a depth or stencil subresource into another texture and checks the
//! copy with a depth or stencil test, since depth and stencil can't be read
//! back on every backend.

use wgpu_test::{
    apply, gpu_test, image::ReadbackBuffers, GpuTestConfiguration, GpuTestInitializer,
    TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(DEPTH_STENCIL_TEXTURE_COPY);
}

#[apply(gpu_test!)]
static DEPTH_STENCIL_TEXTURE_COPY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().limits(wgpu::Limits::downlevel_defaults()))
    .run_async(|ctx| async move {
        for format in [
            wgpu::TextureFormat::Depth16Unorm,
            wgpu::TextureFormat::Depth24Plus,
            wgpu::TextureFormat::Depth24PlusStencil8,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureFormat::Stencil8,
        ] {
            copy_then_test(&ctx, format).await;
        }
    });

const SIZE: u32 = 16;
const LAYERS: u32 = 3;
const MIPS: u32 = 2;
const COPIED_DEPTH: f32 = 0.25;
const COPIED_STENCIL: u32 = 3;

/// Copies mip 1, layer 1 of a texture cleared to depth 0.25 and stencil 3 into
/// mip 1, layer 2 of a texture cleared to depth 1 and stencil 0, then draws at
/// a depth of 0.5 with a `Greater` depth test and an `Equal` stencil test of 3.
/// The draw must show in the copied subresource only.
async fn copy_then_test(ctx: &TestingContext, format: wgpu::TextureFormat) {
    let has_depth = format.has_depth_aspect();
    let has_stencil = format.has_stencil_aspect();
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "
                @vertex
                fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                    let xy = vec2f(vec2u((index << 1) & 2, index & 2)) * 2.0 - 1.0;
                    return vec4f(xy, 0.5, 1.0);
                }

                @fragment
                fn fs() -> @location(0) vec4f {
                    return vec4f(1.0);
                }
                "
                .into(),
            ),
        });
    let stencil_face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::Equal,
        ..Default::default()
    };
    let pipeline = ctx
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format,
                depth_write_enabled: has_depth.then_some(false),
                depth_compare: has_depth.then_some(wgpu::CompareFunction::Greater),
                stencil: if has_stencil {
                    wgpu::StencilState {
                        front: stencil_face,
                        back: stencil_face,
                        read_mask: !0,
                        write_mask: 0,
                    }
                } else {
                    Default::default()
                },
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
            }),
            multiview_mask: None,
            cache: None,
        });

    let texture = || {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: LAYERS,
            },
            mip_level_count: MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let view = |texture: &wgpu::Texture, layer: u32| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_mip_level: 1,
            mip_level_count: Some(1),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        })
    };
    let clear = |encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, depth, stencil| {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(attachment(
                format,
                view,
                wgpu::LoadOp::Clear(depth),
                wgpu::LoadOp::Clear(stencil),
            )),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    };

    let source = texture();
    let destination = texture();
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    clear(
        &mut encoder,
        &view(&source, 1),
        COPIED_DEPTH,
        COPIED_STENCIL,
    );
    for layer in 0..LAYERS {
        clear(&mut encoder, &view(&destination, layer), 1.0, 0);
    }
    let size = SIZE >> 1;
    encoder.copy_texture_to_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &source,
            mip_level: 1,
            origin: wgpu::Origin3d { x: 0, y: 0, z: 1 },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyTextureInfo {
            texture: &destination,
            mip_level: 1,
            origin: wgpu::Origin3d { x: 0, y: 0, z: 2 },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
    );
    ctx.queue.submit([encoder.finish()]);

    for (layer, drawn) in [(1, false), (2, true)] {
        let color = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let target = view(&destination, layer);
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color.create_view(&Default::default()),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(attachment(
                    format,
                    &target,
                    wgpu::LoadOp::Load,
                    wgpu::LoadOp::Load,
                )),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_stencil_reference(COPIED_STENCIL);
            pass.draw(0..3, 0..1);
        }
        let readback = ReadbackBuffers::new(&ctx.device, &color);
        readback.copy_from(&ctx.device, &mut encoder, &color);
        ctx.queue.submit([encoder.finish()]);
        log::info!("{format:?}, mip level 1, layer {layer}");
        let rgb = if drawn { u8::MAX } else { 0 };
        readback
            .assert_buffer_contents(
                ctx,
                &[rgb, rgb, rgb, u8::MAX].repeat((size * size) as usize),
            )
            .await;
    }
}

fn attachment(
    format: wgpu::TextureFormat,
    view: &wgpu::TextureView,
    depth_load: wgpu::LoadOp<f32>,
    stencil_load: wgpu::LoadOp<u32>,
) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: format.has_depth_aspect().then_some(wgpu::Operations {
            load: depth_load,
            store: wgpu::StoreOp::Store,
        }),
        stencil_ops: format.has_stencil_aspect().then_some(wgpu::Operations {
            load: stencil_load,
            store: wgpu::StoreOp::Store,
        }),
    }
}
