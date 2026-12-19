use wgpu::*;
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.push(METAL_RAW_IMPORT);
}

#[apply(gpu_test!)]
static METAL_RAW_IMPORT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default().skip(FailureCase::backend(Backends::all() - Backends::METAL)),
    )
    .run_sync(|ctx| match ctx.adapter_info.backend {
        #[cfg(target_vendor = "apple")]
        wgpu::Backend::Metal => metal_impl::raw_import(&ctx),
        other => unreachable!(
            "test is configured to skip all backends except Metal, but ran on {other:?}"
        ),
    });

#[cfg(target_vendor = "apple")]
mod metal_impl {
    use objc2::runtime::ProtocolObject;
    use objc2::Message as _;
    use objc2_metal::{MTLCommandQueue, MTLDevice, MTLTexture, MTLTextureType};
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };
    use wgpu_hal::{
        metal::{Device as HalMetalDevice, Queue as HalMetalQueue},
        CommandEncoder as HalCommandEncoderApi, CommandEncoderDescriptor, CopyExtent,
        Device as HalDeviceApi, FormatAspects, Queue as HalQueueApi, StateTransition,
        TextureBarrier, TextureCopy, TextureCopyBase,
    };

    use super::*;

    pub fn raw_import(ctx: &wgpu_test::TestingContext) {
        let hal_device = unsafe { ctx.device.as_hal::<wgpu_hal::metal::Api>() }
            .expect("Metal device should expose its HAL device");
        let raw_device = hal_device.raw_device().clone();
        drop(hal_device);

        let features = ctx.device.features();
        let limits = ctx.device.limits();
        // SAFETY: this is the native MTLDevice backing `ctx.device`; the
        // requested features and limits are those already enabled by wgpu.
        let hal_device =
            unsafe { HalMetalDevice::device_from_raw(raw_device.clone(), features, &limits) };
        let imported_device: &ProtocolObject<dyn MTLDevice> = hal_device.raw_device();
        let original_device: &ProtocolObject<dyn MTLDevice> = &raw_device;
        assert!(
            std::ptr::eq(imported_device, original_device),
            "raw device import changed the native MTLDevice identity"
        );

        let hal_queue = unsafe { ctx.queue.as_hal::<wgpu_hal::metal::Api>() }
            .expect("Metal queue should expose its HAL queue");
        let timestamp_period = unsafe { HalQueueApi::get_timestamp_period(&*hal_queue) };
        let raw_queue = hal_queue.as_raw().retain();
        drop(hal_queue);
        // SAFETY: this queue is the native queue belonging to `ctx.device`'s
        // MTLDevice, and its timestamp period comes from the existing HAL queue.
        let hal_queue =
            unsafe { HalMetalQueue::queue_from_raw(raw_queue.clone(), timestamp_period) };
        let imported_queue: &ProtocolObject<dyn MTLCommandQueue> = hal_queue.as_raw();
        let original_queue: &ProtocolObject<dyn MTLCommandQueue> = &raw_queue;
        assert!(
            std::ptr::eq(imported_queue, original_queue),
            "raw queue import changed the native MTLCommandQueue identity"
        );

        let texture_desc = TextureDescriptor {
            label: Some("wgpu-hal raw import test texture"),
            size: Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::COPY_SRC | TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        let source = ctx.device.create_texture(&texture_desc);
        let destination = ctx.device.create_texture(&texture_desc);
        let pattern = [17_u8, 61, 123, 255].repeat(16);
        ctx.queue.write_texture(
            TexelCopyTextureInfo {
                texture: &source,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            &pattern,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: Some(4),
            },
            Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
        );
        ctx.device
            .poll(PollType::wait_indefinitely())
            .expect("source upload should complete before the HAL import");
        let hal_source = unsafe { source.as_hal::<wgpu_hal::metal::Api>() }
            .expect("Metal texture should expose its HAL texture");
        let raw_texture = hal_source.raw_handle().retain();
        drop(hal_source);
        let hal_destination = unsafe { destination.as_hal::<wgpu_hal::metal::Api>() }
            .expect("Metal texture should expose its HAL texture");
        let raw_destination_texture = hal_destination.raw_handle().retain();
        drop(hal_destination);

        let drop_callback_ran = Arc::new(AtomicBool::new(false));
        let callback_flag = Arc::clone(&drop_callback_ran);
        // SAFETY: the texture was created by `ctx.device` on the same native
        // MTLDevice wrapped above. Its exact format, type, layer count, mip
        // count, and extent are supplied. No GPU work is in flight on it.
        let imported_source = unsafe {
            HalMetalDevice::texture_from_raw(
                raw_texture.clone(),
                wgpu::TextureFormat::Rgba8Unorm,
                MTLTextureType::Type2D,
                1,
                1,
                CopyExtent {
                    width: 4,
                    height: 4,
                    depth: 1,
                },
                Some(Box::new(move || {
                    callback_flag.store(true, Ordering::SeqCst)
                })),
            )
        };
        let original_texture: &ProtocolObject<dyn MTLTexture> = &raw_texture;
        assert!(
            std::ptr::eq(imported_source.raw_handle(), original_texture),
            "raw texture import changed the native MTLTexture identity"
        );
        // SAFETY: this texture was also created by `ctx.device` on the same
        // native MTLDevice and has the descriptor supplied to the importer.
        let imported_destination = unsafe {
            HalMetalDevice::texture_from_raw(
                raw_destination_texture,
                wgpu::TextureFormat::Rgba8Unorm,
                MTLTextureType::Type2D,
                1,
                1,
                CopyExtent {
                    width: 4,
                    height: 4,
                    depth: 1,
                },
                None,
            )
        };
        // SAFETY: both imported textures remain alive through fence completion,
        // and the matching destroy calls below balance these counters.
        unsafe {
            HalDeviceApi::add_raw_texture(&hal_device, &imported_source);
            HalDeviceApi::add_raw_texture(&hal_device, &imported_destination);
        }

        // Record a real texture copy on the imported HAL queue. The source
        // upload was completed before recording, so its initial contents are
        // defined and there is no cross-queue ownership gap.
        let mut encoder = unsafe {
            HalDeviceApi::create_command_encoder(
                &hal_device,
                &CommandEncoderDescriptor {
                    label: Some("wgpu-hal raw import test"),
                    queue: &hal_queue,
                },
            )
        }
        .expect("raw imported device should create a command encoder");
        unsafe {
            HalCommandEncoderApi::begin_encoding(&mut encoder, Some("copy imported texture"))
        }
        .expect("raw imported command encoder should begin recording");
        let source_base = TextureCopyBase {
            mip_level: 0,
            array_layer: 0,
            origin: Origin3d::ZERO,
            aspect: FormatAspects::COLOR,
        };
        // SAFETY: both textures have one mip, one layer and matching 4x4
        // RGBA8 descriptors; the source is initialized and the destination is
        // fully overwritten by this copy.
        unsafe {
            HalCommandEncoderApi::transition_textures(
                &mut encoder,
                [
                    TextureBarrier {
                        texture: &imported_source,
                        range: wgpu::ImageSubresourceRange::default(),
                        queue_family_ownership_transfer: None,
                        usage: StateTransition {
                            from: wgpu::TextureUses::UNKNOWN,
                            to: wgpu::TextureUses::COPY_SRC,
                        },
                    },
                    TextureBarrier {
                        texture: &imported_destination,
                        range: wgpu::ImageSubresourceRange::default(),
                        queue_family_ownership_transfer: None,
                        usage: StateTransition {
                            from: wgpu::TextureUses::UNINITIALIZED,
                            to: wgpu::TextureUses::COPY_DST,
                        },
                    },
                ]
                .into_iter(),
            );
            HalCommandEncoderApi::copy_texture_to_texture(
                &mut encoder,
                &imported_source,
                wgpu::TextureUses::COPY_SRC,
                &imported_destination,
                std::iter::once(TextureCopy {
                    src_base: source_base.clone(),
                    dst_base: source_base,
                    size: CopyExtent {
                        width: 4,
                        height: 4,
                        depth: 1,
                    },
                }),
            );
        }
        let command = unsafe { HalCommandEncoderApi::end_encoding(&mut encoder) }
            .expect("raw imported command encoder should finish recording");
        let mut fence = unsafe { HalDeviceApi::create_fence(&hal_device) }
            .expect("raw imported device should create a fence");
        unsafe { HalQueueApi::submit(&hal_queue, &[&command], &[], (&mut fence, 1)) }
            .expect("raw imported queue should submit the command buffer");
        let completed = unsafe {
            HalDeviceApi::wait(
                &hal_device,
                &fence,
                1,
                Some(std::time::Duration::from_secs(10)),
            )
        }
        .expect("waiting on the raw imported queue should succeed");
        assert!(completed, "raw imported queue submission timed out");
        // SAFETY: the preceding fence confirms the queue has finished using
        // both imports; these calls balance `add_raw_texture` above.
        unsafe {
            HalDeviceApi::destroy_texture(&hal_device, imported_source);
            HalDeviceApi::destroy_texture(&hal_device, imported_destination);
        }
        assert!(
            drop_callback_ran.load(Ordering::SeqCst),
            "raw texture drop callback did not run after GPU completion"
        );
    }
}
