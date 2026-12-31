use wgpu::util::DeviceExt;
use wgpu_test::{
    apply, fail, gpu_test, image::ReadbackBuffers, FailureCase, GpuTestConfiguration,
    GpuTestInitializer, TestParameters,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(COPY_COMPRESSED_TEXTURE_TO_TEXTURE);
    vec.push(COPY_OVERFLOW_Z);
    vec.push(COPY_TEXTURE_TO_TEXTURE_3D);
    vec.push(COPY_TEXTURE_TO_TEXTURE_LAYERS);
    vec.push(COPY_UNALIGNED_ROWS);
    vec.push(COPY_UNALIGNED_COMPRESSED_ROWS);
}

#[apply(gpu_test!)]
static COPY_TEXTURE_TO_TEXTURE_3D: GpuTestConfiguration =
    GpuTestConfiguration::new().run_async(copy_texture_to_texture_3d);

async fn copy_texture_to_texture_3d(ctx: wgpu_test::TestingContext) {
    struct Case {
        name: &'static str,
        src_origin: wgpu::Origin3d,
        dst_origin: wgpu::Origin3d,
        size: wgpu::Extent3d,
    }

    const TEXTURE_SIZE: wgpu::Extent3d = wgpu::Extent3d {
        width: 7,
        height: 5,
        depth_or_array_layers: 6,
    };

    let cases = [
        Case {
            name: "full texture",
            src_origin: wgpu::Origin3d::ZERO,
            dst_origin: wgpu::Origin3d::ZERO,
            size: TEXTURE_SIZE,
        },
        Case {
            name: "depth subrange",
            src_origin: wgpu::Origin3d { x: 0, y: 0, z: 1 },
            dst_origin: wgpu::Origin3d { x: 0, y: 0, z: 2 },
            size: wgpu::Extent3d {
                width: 7,
                height: 5,
                depth_or_array_layers: 4,
            },
        },
        Case {
            name: "offset subvolume",
            src_origin: wgpu::Origin3d { x: 1, y: 1, z: 2 },
            dst_origin: wgpu::Origin3d { x: 3, y: 0, z: 1 },
            size: wgpu::Extent3d {
                width: 3,
                height: 3,
                depth_or_array_layers: 2,
            },
        },
    ];

    let descriptor = wgpu::TextureDescriptor {
        label: None,
        dimension: wgpu::TextureDimension::D3,
        size: TEXTURE_SIZE,
        format: wgpu::TextureFormat::R8Uint,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        mip_level_count: 1,
        sample_count: 1,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };
    let texel_count =
        (TEXTURE_SIZE.width * TEXTURE_SIZE.height * TEXTURE_SIZE.depth_or_array_layers) as usize;
    let src_data: Vec<u8> = (1..=texel_count).map(|value| value as u8).collect();
    let src = ctx.device.create_texture_with_data(
        &ctx.queue,
        &descriptor,
        wgpu::util::TextureDataOrder::LayerMajor,
        &src_data,
    );
    let index = |origin: wgpu::Origin3d, z, y| {
        (((origin.z + z) * TEXTURE_SIZE.height + origin.y + y) * TEXTURE_SIZE.width + origin.x)
            as usize
    };

    for case in cases {
        let mut expected = vec![0; texel_count];
        for z in 0..case.size.depth_or_array_layers {
            for y in 0..case.size.height {
                let src_start = index(case.src_origin, z, y);
                let dst_start = index(case.dst_origin, z, y);
                let width = case.size.width as usize;
                expected[dst_start..dst_start + width]
                    .copy_from_slice(&src_data[src_start..src_start + width]);
            }
        }

        let dst = ctx.device.create_texture(&descriptor);
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                origin: case.src_origin,
                ..src.as_image_copy()
            },
            wgpu::TexelCopyTextureInfo {
                origin: case.dst_origin,
                ..dst.as_image_copy()
            },
            case.size,
        );

        let readback = ReadbackBuffers::new(&ctx.device, &dst);
        readback.copy_from(&ctx.device, &mut encoder, &dst);
        ctx.queue.submit(Some(encoder.finish()));

        let actual = readback.retrieve(&ctx, wgpu::TextureAspect::All).await;
        assert_eq!(actual.all(), expected, "{}", case.name);
    }
}

#[apply(gpu_test!)]
static COPY_OVERFLOW_Z: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().enable_noop())
    .run_sync(|ctx| {
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

        let t1 = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            dimension: wgpu::TextureDimension::D2,
            size: wgpu::Extent3d {
                width: 256,
                height: 256,
                depth_or_array_layers: 1,
            },
            format: wgpu::TextureFormat::Rgba8Uint,
            usage: wgpu::TextureUsages::COPY_DST,
            mip_level_count: 1,
            sample_count: 1,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let t2 = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            dimension: wgpu::TextureDimension::D2,
            size: wgpu::Extent3d {
                width: 256,
                height: 256,
                depth_or_array_layers: 1,
            },
            format: wgpu::TextureFormat::Rgba8Uint,
            usage: wgpu::TextureUsages::COPY_DST,
            mip_level_count: 1,
            sample_count: 1,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        fail(
            &ctx.device,
            || {
                // Validation should catch the silly selected z layer range without panicking.
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &t1,
                        mip_level: 1,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &t2,
                        mip_level: 1,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: 3824276442,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: 100,
                        height: 3,
                        depth_or_array_layers: 613286111,
                    },
                );
                ctx.queue.submit(Some(encoder.finish()));
            },
            Some("unable to select texture mip level"),
        );
    });

#[apply(gpu_test!)]
static COPY_UNALIGNED_ROWS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().features(wgpu::Features::UNRESTRICTED_BYTES_PER_ROW))
    .run_async(|ctx| {
        copy_unaligned_rows(
            ctx,
            &[
                wgpu::TextureFormat::R8Unorm,
                wgpu::TextureFormat::Rg8Unorm,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureFormat::Rgba32Float,
                wgpu::TextureFormat::Depth16Unorm,
                wgpu::TextureFormat::Stencil8,
            ],
        )
    });

#[apply(gpu_test!)]
static COPY_UNALIGNED_COMPRESSED_ROWS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(
                wgpu::Features::UNRESTRICTED_BYTES_PER_ROW | wgpu::Features::TEXTURE_COMPRESSION_BC,
            )
            // GL doesn't implement copies from compressed textures to buffers.
            .skip(FailureCase::backend(wgpu::Backends::GL)),
    )
    .run_async(|ctx| {
        copy_unaligned_rows(
            ctx,
            &[
                wgpu::TextureFormat::Bc1RgbaUnorm,
                wgpu::TextureFormat::Bc7RgbaUnorm,
            ],
        )
    });

/// Copies an array texture from a buffer and back, with rows and images padded by one block
/// and a non-zero offset, so copies must honour a `bytes_per_row` that is neither tight nor a
/// multiple of 256.
async fn copy_unaligned_rows(ctx: wgpu_test::TestingContext, formats: &[wgpu::TextureFormat]) {
    const BLOCKS: wgpu::Extent3d = wgpu::Extent3d {
        width: 3,
        height: 2,
        depth_or_array_layers: 2,
    };
    const OFFSET: u32 = 16;
    for &format in formats {
        if format.is_depth_stencil_format()
            && !ctx
                .adapter_downlevel_capabilities
                .flags
                .contains(wgpu::DownlevelFlags::DEPTH_TEXTURE_AND_BUFFER_COPIES)
        {
            continue;
        }
        let (block_width, block_height) = format.block_dimensions();
        let block_size = format.block_copy_size(None).unwrap();
        let size = wgpu::Extent3d {
            width: BLOCKS.width * block_width,
            height: BLOCKS.height * block_height,
            depth_or_array_layers: BLOCKS.depth_or_array_layers,
        };
        let bytes_per_row = (BLOCKS.width + 1) * block_size;
        let rows_per_image = BLOCKS.height + 1;
        let layout = wgpu::TexelCopyBufferLayout {
            offset: OFFSET.into(),
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(rows_per_image),
        };
        let image_bytes = bytes_per_row * rows_per_image;
        let data: Vec<u8> = (0..OFFSET + image_bytes * BLOCKS.depth_or_array_layers)
            .map(|index| {
                let Some(byte) = index.checked_sub(OFFSET) else {
                    return 0;
                };
                let row = byte % image_bytes / bytes_per_row;
                let row_byte = byte % bytes_per_row;
                if row < BLOCKS.height && row_byte < BLOCKS.width * block_size {
                    byte as u8 | 1
                } else {
                    0
                }
            })
            .collect();
        let upload = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &data,
                usage: wgpu::BufferUsages::COPY_SRC,
            });
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            dimension: wgpu::TextureDimension::D2,
            size,
            format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            mip_level_count: 1,
            sample_count: 1,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: data.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &upload,
                layout,
            },
            texture.as_image_copy(),
            size,
        );
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout,
            },
            size,
        );
        ctx.queue.submit(Some(encoder.finish()));

        readback.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        assert_eq!(
            *readback.slice(..).get_mapped_range().unwrap(),
            data[..],
            "{format:?}"
        );
    }
}

/// Copies between different mip levels, array layers and origins of array and cube textures.
///
/// The result goes through a copy to an array texture, as GL can't copy cube textures to buffers.
#[apply(gpu_test!)]
static COPY_TEXTURE_TO_TEXTURE_LAYERS: GpuTestConfiguration =
    GpuTestConfiguration::new().run_async(copy_texture_to_texture_layers);

async fn copy_texture_to_texture_layers(ctx: wgpu_test::TestingContext) {
    const LAYERS: u32 = 6;
    // Mip level 1 of 8 texels and mip level 2 of 16 texels are both 4 texels wide.
    const MIP_SIZE: u32 = 4;
    const SRC_MIP: u32 = 1;
    const DST_MIP: u32 = 2;
    const SRC_ORIGIN: wgpu::Origin3d = wgpu::Origin3d { x: 1, y: 0, z: 1 };
    const DST_ORIGIN: wgpu::Origin3d = wgpu::Origin3d { x: 0, y: 2, z: 3 };
    const COPY_SIZE: wgpu::Extent3d = wgpu::Extent3d {
        width: 3,
        height: 2,
        depth_or_array_layers: 2,
    };
    const MIP_EXTENT: wgpu::Extent3d = wgpu::Extent3d {
        width: MIP_SIZE,
        height: MIP_SIZE,
        depth_or_array_layers: LAYERS,
    };

    let index = |origin: wgpu::Origin3d, x, y, z| {
        (((origin.z + z) * MIP_SIZE + origin.y + y) * MIP_SIZE + origin.x + x) as usize
    };
    let texel_count = MIP_SIZE * MIP_SIZE * LAYERS;
    let src_data: Vec<[u8; 4]> = (1..=texel_count).map(|value| [value as u8; 4]).collect();
    let mut expected = vec![[0; 4]; texel_count as usize];
    for z in 0..COPY_SIZE.depth_or_array_layers {
        for y in 0..COPY_SIZE.height {
            for x in 0..COPY_SIZE.width {
                expected[index(DST_ORIGIN, x, y, z)] = src_data[index(SRC_ORIGIN, x, y, z)];
            }
        }
    }

    let texture = |size, mip_level_count, dimension| {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            dimension: wgpu::TextureDimension::D2,
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: LAYERS,
            },
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            mip_level_count,
            sample_count: 1,
            view_formats: &[],
            texture_binding_view_dimension: Some(dimension),
        })
    };
    let array = wgpu::TextureViewDimension::D2Array;
    let cube = wgpu::TextureViewDimension::Cube;
    for (src_dimension, dst_dimension) in
        [(array, array), (array, cube), (cube, array), (cube, cube)]
    {
        let src = texture(8, 2, src_dimension);
        let dst = texture(16, 3, dst_dimension);
        let result = texture(MIP_SIZE, 1, array);
        let src_mip = wgpu::TexelCopyTextureInfo {
            mip_level: SRC_MIP,
            ..src.as_image_copy()
        };
        let dst_mip = wgpu::TexelCopyTextureInfo {
            mip_level: DST_MIP,
            ..dst.as_image_copy()
        };
        ctx.queue.write_texture(
            src_mip,
            src_data.as_flattened(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(MIP_SIZE * 4),
                rows_per_image: Some(MIP_SIZE),
            },
            MIP_EXTENT,
        );

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                origin: SRC_ORIGIN,
                ..src_mip
            },
            wgpu::TexelCopyTextureInfo {
                origin: DST_ORIGIN,
                ..dst_mip
            },
            COPY_SIZE,
        );
        encoder.copy_texture_to_texture(dst_mip, result.as_image_copy(), MIP_EXTENT);
        let readback = ReadbackBuffers::new(&ctx.device, &result);
        readback.copy_from(&ctx.device, &mut encoder, &result);
        ctx.queue.submit([encoder.finish()]);

        let actual = readback.retrieve(&ctx, wgpu::TextureAspect::All).await;
        assert_eq!(
            actual.all(),
            expected.as_flattened(),
            "{src_dimension:?} to {dst_dimension:?}"
        );
    }
}

/// Copies a compressed mip level whose size is not a multiple of the block size.
///
/// The result is drawn, as GL can't copy compressed textures to buffers.
#[apply(gpu_test!)]
static COPY_COMPRESSED_TEXTURE_TO_TEXTURE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::TEXTURE_COMPRESSION_BC)
            // WebGL can't copy compressed textures.
            .skip(FailureCase::webgl2()),
    )
    .run_async(copy_compressed_texture_to_texture);

async fn copy_compressed_texture_to_texture(ctx: wgpu_test::TestingContext) {
    const MIP: u32 = 1;
    const MIP_SIZE: u32 = 6;
    // RGB565 endpoints and the color they decode to, one per block of the 2x2 blocks.
    const BLOCKS: [(u16, [u8; 4]); 4] = [
        (0xf800, [255, 0, 0, 255]),
        (0x07e0, [0, 255, 0, 255]),
        (0x001f, [0, 0, 255, 255]),
        (0xffff, [255, 255, 255, 255]),
    ];

    let texture = || {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            dimension: wgpu::TextureDimension::D2,
            size: wgpu::Extent3d {
                width: 12,
                height: 12,
                depth_or_array_layers: 1,
            },
            format: wgpu::TextureFormat::Bc1RgbaUnorm,
            usage: wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            mip_level_count: 2,
            sample_count: 1,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let src = texture();
    let dst = texture();
    let physical_size = wgpu::Extent3d {
        width: 8,
        height: 8,
        depth_or_array_layers: 1,
    };
    let data: Vec<u8> = BLOCKS
        .iter()
        .flat_map(|(endpoint, _)| {
            let [low, high] = endpoint.to_le_bytes();
            [low, high, 0, 0, 0, 0, 0, 0]
        })
        .collect();
    let mip = |texture| wgpu::TexelCopyTextureInfo {
        mip_level: MIP,
        ..wgpu::Texture::as_image_copy(texture)
    };
    ctx.queue.write_texture(
        mip(&src),
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: None,
        },
        physical_size,
    );

    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "
                @group(0) @binding(0) var tex: texture_2d<f32>;

                @vertex
                fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                    let xy = vec2f(vec2u((index << 1) & 2, index & 2)) * 2.0 - 1.0;
                    return vec4f(xy, 0.0, 1.0);
                }

                @fragment
                fn fs(@builtin(position) position: vec4f) -> @location(0) vec4f {
                    return textureLoad(tex, vec2u(position.xy), 0);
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
            depth_stencil: None,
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
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&dst.create_view(
                &wgpu::TextureViewDescriptor {
                    base_mip_level: MIP,
                    ..Default::default()
                },
            )),
        }],
    });
    let target = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        dimension: wgpu::TextureDimension::D2,
        size: wgpu::Extent3d {
            width: MIP_SIZE,
            height: MIP_SIZE,
            depth_or_array_layers: 1,
        },
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        mip_level_count: 1,
        sample_count: 1,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_texture(mip(&src), mip(&dst), physical_size);
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.create_view(&wgpu::TextureViewDescriptor::default()),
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
    let readback = ReadbackBuffers::new(&ctx.device, &target);
    readback.copy_from(&ctx.device, &mut encoder, &target);
    ctx.queue.submit([encoder.finish()]);

    let expected: Vec<u8> = (0..MIP_SIZE * MIP_SIZE)
        .flat_map(|index| {
            let (x, y) = (index % MIP_SIZE, index / MIP_SIZE);
            BLOCKS[(y / 4 * 2 + x / 4) as usize].1
        })
        .collect();
    readback.assert_buffer_contents(&ctx, &expected).await;
}
