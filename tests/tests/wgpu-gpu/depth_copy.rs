//! Copies depth into mip levels and array layers of a texture, then uses it
//! in a depth test. On the Intel Iris Plus 655, Metal blits into a depth
//! texture are not seen by a later depth test, except in the first mip level
//! of the first array layer.

use wgpu_test::{
    apply, gpu_test, image::ReadbackBuffers, FailureCase, GpuTestConfiguration, GpuTestInitializer,
    TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        DEPTH_TEST_AFTER_TEXTURE_COPY,
        DEPTH_TEST_AFTER_WRITE_TEXTURE,
    ]);
}

#[apply(gpu_test!)]
static DEPTH_TEST_AFTER_TEXTURE_COPY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .limits(wgpu::Limits::downlevel_defaults())
            // The GL backend copies textures through a color framebuffer, which
            // can't read a depth texture.
            .expect_fail(FailureCase::backend(wgpu::Backends::GL)),
    )
    .run_async(|ctx| depth_test_after_copy(ctx, wgpu::TextureFormat::Depth32Float, false));

#[apply(gpu_test!)]
static DEPTH_TEST_AFTER_WRITE_TEXTURE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(wgpu::DownlevelFlags::DEPTH_TEXTURE_AND_BUFFER_COPIES)
            .limits(wgpu::Limits::downlevel_defaults()),
    )
    .run_async(|ctx| depth_test_after_copy(ctx, wgpu::TextureFormat::Depth16Unorm, true));

const SIZE: u32 = 16;
const LAYERS: u32 = 3;
const MIPS: u32 = 2;

/// Clears a subresource of a depth texture to 1, copies a depth of about a
/// quarter over it, and draws at a depth of one half with a `Greater` test.
/// The draw only shows if the test sees the copy.
async fn depth_test_after_copy(ctx: TestingContext, format: wgpu::TextureFormat, upload: bool) {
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
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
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

    let depth_texture = |size: u32, layers: u32, mips: u32| {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: layers,
            },
            mip_level_count: mips,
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
    let clear = |encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, depth: f32| {
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(depth),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    };

    let destination = depth_texture(SIZE, LAYERS, MIPS);
    for (mip_level, layer) in [(0, 0), (0, 2), (1, 0), (1, 1)] {
        let size = SIZE >> mip_level;
        let target = destination.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_mip_level: mip_level,
            mip_level_count: Some(1),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let copy_destination = wgpu::TexelCopyTextureInfo {
            texture: &destination,
            mip_level,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: wgpu::TextureAspect::All,
        };
        let extent = wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        };

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        clear(&mut encoder, &target, 1.0);
        if upload {
            ctx.queue.submit([encoder.finish()]);
            // 0x4000 is a quarter, give or take.
            let texels = vec![0x4000_u16; (size * size) as usize];
            ctx.queue.write_texture(
                copy_destination,
                bytemuck::cast_slice(&texels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 2),
                    rows_per_image: None,
                },
                extent,
            );
            encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        } else {
            let source = depth_texture(size, 1, 1);
            clear(&mut encoder, &source.create_view(&Default::default()), 0.25);
            encoder.copy_texture_to_texture(source.as_image_copy(), copy_destination, extent);
        }

        let color = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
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
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, 0..1);
        }
        let readback = ReadbackBuffers::new(&ctx.device, &color);
        readback.copy_from(&ctx.device, &mut encoder, &color);
        ctx.queue.submit([encoder.finish()]);
        log::info!("mip level {mip_level}, layer {layer}");
        readback
            .assert_buffer_contents(&ctx, &vec![u8::MAX; (size * size * 4) as usize])
            .await;
    }
}
