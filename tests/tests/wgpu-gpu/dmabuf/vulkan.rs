//! Tests of the Vulkan HAL DMA-buf import support
//!
//! These tests use the Vulkan API directly to create textures and export
//! as DMA-bufs, and then import those DMA-bufs to wgpu.
//!
//! Support is format-dependent, so must be queried at runtime. For safety,
//! the tests fail (rather than silently skip) if required support is not
//! present. `FailureCase`s are configured to tolerate this, as necessary.
//!
//! On llvmpipe, access to `/dev/udmabuf` is required, which unfortunately
//! means these tests don't run in CI.

use std::fs::File;
use std::os::fd::OwnedFd;

use ash::vk;
use wgpu::{
    hal::{api::Vulkan, vulkan as hal_vk},
    Backends, Extent3d, Features, TextureDimension, TextureFormat, TextureUsages, TextureUses,
};
use wgpu_test::{
    apply, gpu_test, image::ReadbackBuffers, FailureCase, GpuTestConfiguration, TestParameters,
    TestingContext,
};

use super::{export::Vk, hal_descriptor};

const WIDTH: u32 = 256;
const HEIGHT: u32 = 64;

const DRM_FORMAT_MOD_LINEAR: u64 = 0;

const RGBA_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::SAMPLED.as_raw()
        | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

fn vulkan_dmabuf_test_parameters() -> TestParameters {
    let mut params =
        TestParameters::default().skip(FailureCase::backend(Backends::all() - Backends::VULKAN));

    // llvmpipe uses `/dev/udmabuf` to write data to DMA-bufs. Sadly, it is not available in CI.
    if File::open("/dev/udmabuf").is_err() {
        params = params.skip(FailureCase::llvmpipe());
    }

    params
}

#[apply(gpu_test!)]
pub static VULKAN_IMPORT_RGBA_SINGLE_FD: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(vulkan_dmabuf_test_parameters())
    .run_async(|ctx| async move {
        rgba_round_trip(&ctx, false).await;
    });

/* TODO: Finish `multi_fd` support in `rgba_round_trip` and enable this test.
/// Imports an RGBA texture split across multiple DMA-bufs
/// (for example, a compression format that stores metadata separately).
#[apply(gpu_test!)]
pub static VULKAN_IMPORT_RGBA_MULTI_FD: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .skip(FailureCase::backend(Backends::all() - Backends::VULKAN))
            // Support is not universal, and test will fail if missing.
            // TODO: Identify some working hardware and require when possible.
            .expect_fail(FailureCase::always().flaky())
    )
    .run_async(|ctx| async move {
        rgba_round_trip(&ctx, true).await;
    });
*/

#[apply(gpu_test!)]
pub static VULKAN_IMPORT_NV12_SINGLE_FD: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(vulkan_dmabuf_test_parameters().features(Features::TEXTURE_FORMAT_NV12))
    .run_async(|ctx| async move {
        nv12_import(&ctx, false).await;
    });

#[apply(gpu_test!)]
pub static VULKAN_IMPORT_NV12_MULTI_FD: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        vulkan_dmabuf_test_parameters()
            // Support is not universal, and test will fail if missing.
            // TODO: Identify some working hardware and require when possible.
            // lavapipe almost supports this, but has a bug.
            .expect_fail(FailureCase::always().flaky()),
    )
    .run_async(|ctx| async move {
        nv12_import(&ctx, true).await;
    });

async fn rgba_round_trip(ctx: &TestingContext, multi_fd: bool) {
    let hal_device = unsafe { ctx.device.as_hal::<Vulkan>() }.unwrap();
    let vk = Vk::new(&hal_device);

    // To actually test multi_fd, we need something that can export multiple FDs,
    // and we need to call `texture_from_dmabuf_fds` instead of the single-FD import.
    assert!(!multi_fd, "multi_fd support is incomplete");

    let modifiers: Vec<_> = vk
        .modifiers(
            vk::Format::R8G8B8A8_UNORM,
            RGBA_USAGE,
            vk::ImageCreateFlags::empty(),
            &[],
            vk::ExternalMemoryFeatureFlags::IMPORTABLE | vk::ExternalMemoryFeatureFlags::EXPORTABLE,
        )
        .into_iter()
        .filter(|m| {
            if multi_fd {
                m.plane_count > 1
            } else {
                m.plane_count == 1
            }
        })
        .collect();

    // It would be nice if we could report this as a SKIP, but we aren't
    // able to do that at runtime.
    assert!(!modifiers.is_empty(), "No supported format found");

    let source_desc = texture_descriptor(TextureFormat::Rgba8Unorm, TextureUsages::COPY_DST);
    let source = vk.create_exported_image(
        &hal_device,
        &ctx.device,
        &source_desc,
        vk::Format::R8G8B8A8_UNORM,
        RGBA_USAGE,
        &modifiers,
    );

    let expected = pattern(WIDTH, HEIGHT, 4, 0);
    ctx.queue.write_texture(
        source.texture.as_image_copy(),
        &expected,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(WIDTH * 4),
            rows_per_image: None,
        },
        source_desc.size,
    );
    ctx.queue.submit([]);
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();

    let desc = texture_descriptor(
        TextureFormat::Rgba8Unorm,
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC,
    );
    let hal_texture = unsafe {
        hal_device.texture_from_dmabuf_fd(
            source.fd,
            &hal_descriptor(&desc),
            source.modifier.modifier,
            &source.layouts,
        )
    }
    .unwrap();
    let texture = wrap_imported(ctx, hal_texture, &desc, TextureUses::UNINITIALIZED);

    let readback = ReadbackBuffers::new(&ctx.device, &texture);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    readback.copy_from(&ctx.device, &mut encoder, &texture);
    ctx.queue.submit([encoder.finish()]);
    let actual = readback.retrieve(ctx, wgpu::TextureAspect::All).await;
    assert_bytes_eq("RGBA8", actual.all(), &expected);
}

async fn nv12_import(ctx: &TestingContext, multi_fd: bool) {
    let hal_device = unsafe { ctx.device.as_hal::<Vulkan>() }.unwrap();
    let vk = Vk::new(&hal_device);

    // These match the flags and usage that wgpu-hal uses for the imported image.
    let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
    if multi_fd {
        flags |= vk::ImageCreateFlags::DISJOINT;
    }

    // It would be nice if we could report lack of format support as a SKIP, but
    // we aren't able to do that at runtime.

    let linear = vk
        .modifiers(
            vk::Format::G8_B8R8_2PLANE_420_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC,
            flags,
            &[
                vk::Format::G8_B8R8_2PLANE_420_UNORM,
                vk::Format::R8_UNORM,
                vk::Format::R8G8_UNORM,
            ],
            vk::ExternalMemoryFeatureFlags::IMPORTABLE,
        )
        .into_iter()
        .find(|m| m.modifier == DRM_FORMAT_MOD_LINEAR)
        .expect("No supported format found");

    if multi_fd {
        assert!(
            linear.features.contains(vk::FormatFeatureFlags::DISJOINT),
            "Missing support for DISJOINT import of linear NV12",
        );
    }

    let y_stride = u64::from(WIDTH);
    let uv_stride = u64::from(WIDTH);
    let y_size = y_stride * u64::from(HEIGHT);
    let uv_size = uv_stride * u64::from(HEIGHT / 2);
    let y_expected = pattern(WIDTH, HEIGHT, 1, 0);
    let uv_expected = pattern(WIDTH / 2, HEIGHT / 2, 2, 1);

    let mut buffers = Vec::new();
    let mut fds: Vec<OwnedFd> = Vec::new();
    let planes = if multi_fd {
        for (size, stride, data) in [
            (y_size, y_stride, &y_expected),
            (uv_size, uv_stride, &uv_expected),
        ] {
            let buffer = vk.create_exportable_buffer(&ctx.device, size).unwrap();
            let mut contents = vec![0xa5; size as usize];
            place(&mut contents, 0, stride, data, size / stride);
            ctx.queue.write_buffer(&buffer.buffer, 0, &contents);
            fds.push(vk.buffer_fd(&buffer));
            buffers.push(buffer);
        }
        [
            hal_vk::DmaBufPlane {
                fd_index: 0,
                layout: hal_vk::DmaBufPlaneLayout {
                    offset: 0,
                    stride: y_stride,
                },
            },
            hal_vk::DmaBufPlane {
                fd_index: 1,
                layout: hal_vk::DmaBufPlaneLayout {
                    offset: 0,
                    stride: uv_stride,
                },
            },
        ]
    } else {
        let uv_offset = y_size.next_multiple_of(4096);
        let size = uv_offset + uv_size;
        let buffer = vk.create_exportable_buffer(&ctx.device, size).unwrap();
        let mut contents = vec![0xa5; size as usize];
        place(&mut contents, 0, y_stride, &y_expected, u64::from(HEIGHT));
        place(
            &mut contents,
            uv_offset,
            uv_stride,
            &uv_expected,
            u64::from(HEIGHT / 2),
        );
        ctx.queue.write_buffer(&buffer.buffer, 0, &contents);
        fds.push(vk.buffer_fd(&buffer));
        buffers.push(buffer);
        [
            hal_vk::DmaBufPlane {
                fd_index: 0,
                layout: hal_vk::DmaBufPlaneLayout {
                    offset: 0,
                    stride: y_stride,
                },
            },
            hal_vk::DmaBufPlane {
                fd_index: 0,
                layout: hal_vk::DmaBufPlaneLayout {
                    offset: uv_offset,
                    stride: uv_stride,
                },
            },
        ]
    };
    ctx.queue.submit([]);
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();

    let desc = texture_descriptor(
        TextureFormat::NV12,
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC,
    );
    let hal_desc = hal_descriptor(&desc);
    let hal_texture = if multi_fd {
        unsafe {
            hal_device.texture_from_dmabuf_fds(fds, &planes, &hal_desc, DRM_FORMAT_MOD_LINEAR)
        }
    } else {
        let fd = fds.pop().unwrap();
        let layouts = planes.map(|plane| plane.layout);
        unsafe { hal_device.texture_from_dmabuf_fd(fd, &hal_desc, DRM_FORMAT_MOD_LINEAR, &layouts) }
    }
    .unwrap();
    let texture = wrap_imported(ctx, hal_texture, &desc, TextureUses::UNINITIALIZED);

    let y_texture = plane_texture(ctx, TextureFormat::R8Unorm, WIDTH, HEIGHT);
    let uv_texture = plane_texture(ctx, TextureFormat::Rg8Unorm, WIDTH / 2, HEIGHT / 2);
    let y_readback = ReadbackBuffers::new(&ctx.device, &y_texture);
    let uv_readback = ReadbackBuffers::new(&ctx.device, &uv_texture);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    for (aspect, plane_texture) in [
        (wgpu::TextureAspect::Plane0, &y_texture),
        (wgpu::TextureAspect::Plane1, &uv_texture),
    ] {
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect,
            },
            plane_texture.as_image_copy(),
            plane_texture.size(),
        );
    }
    y_readback.copy_from(&ctx.device, &mut encoder, &y_texture);
    uv_readback.copy_from(&ctx.device, &mut encoder, &uv_texture);
    ctx.queue.submit([encoder.finish()]);

    let y_actual = y_readback.retrieve(ctx, wgpu::TextureAspect::All).await;
    let uv_actual = uv_readback.retrieve(ctx, wgpu::TextureAspect::All).await;
    assert_bytes_eq("NV12 Y plane", y_actual.all(), &y_expected);
    assert_bytes_eq("NV12 UV plane", uv_actual.all(), &uv_expected);

    for buffer in buffers {
        vk.free_buffer(&ctx.device, buffer);
    }
}

fn texture_descriptor(
    format: TextureFormat,
    usage: TextureUsages,
) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: Some("DMA-buf import test"),
        size: Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    }
}

fn wrap_imported(
    ctx: &TestingContext,
    hal_texture: hal_vk::Texture,
    desc: &wgpu::TextureDescriptor,
    initial_state: TextureUses,
) -> wgpu::Texture {
    unsafe {
        ctx.device
            .create_texture_from_hal::<Vulkan>(hal_texture, desc, initial_state, true)
    }
}

fn plane_texture(
    ctx: &TestingContext,
    format: TextureFormat,
    width: u32,
    height: u32,
) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::COPY_SRC | TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// Tightly packed texel data whose bytes depend on position and channel.
fn pattern(width: u32, height: u32, channels: u32, first_channel: u32) -> Vec<u8> {
    let mut data = Vec::with_capacity((width * height * channels) as usize);
    for y in 0..height {
        for x in 0..width {
            for c in first_channel..first_channel + channels {
                data.push((x * 3 + y * 7 + c * 85) as u8 ^ (y as u8).rotate_left(4));
            }
        }
    }
    data
}

/// Copies tightly packed `rows` from `data` into `dst` at `offset` with `stride`.
fn place(dst: &mut [u8], offset: u64, stride: u64, data: &[u8], rows: u64) {
    let row_len = data.len() / rows as usize;
    for (i, row) in data.chunks_exact(row_len).enumerate() {
        let start = (offset + i as u64 * stride) as usize;
        dst[start..start + row_len].copy_from_slice(row);
    }
}

fn assert_bytes_eq(what: &str, actual: &[u8], expected: &[u8]) {
    assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
    let mismatches = actual.iter().zip(expected).filter(|(a, e)| a != e).count();
    if let Some(first) = actual.iter().zip(expected).position(|(a, e)| a != e) {
        panic!(
            "{what}: {mismatches} of {} bytes differ; first at byte {first}: got {:#04x}, expected {:#04x}",
            actual.len(),
            actual[first],
            expected[first],
        );
    }
}
