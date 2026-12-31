use block2::StackBlock;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{ProtocolObject, Sel};
use objc2::{available, sel};
use objc2_foundation::{ns_string, NSError, NSOperatingSystemVersion, NSProcessInfo, NSString};
use objc2_metal::{
    MTLArgumentBuffersTier, MTLCommandQueueDescriptor, MTLCompileOptions, MTLCounterSamplingPoint,
    MTLDevice, MTLFeatureSet, MTLGPUFamily, MTLIndirectAccelerationStructureInstanceDescriptor,
    MTLLanguageVersion, MTLLogLevel, MTLLogState, MTLLogStateDescriptor, MTLPixelFormat,
    MTLReadWriteTextureTier,
};
use wgt::{AstcBlock, AstcChannel};

use alloc::{string::ToString as _, sync::Arc, vec::Vec};
use core::ptr::NonNull;
use wgpu_sync::{atomic, Mutex, OnceCell};

use crate::metal::QueueShared;

use super::{OsFeatures, TimestampQuerySupport};

/// Check if a device's class has a given method in its method table.
///
/// This mirrors the check that `objc2` performs internally (when `debug_assertions`
/// is active) before sending a message. We use it to skip method calls that would
/// panic on proxy objects like Apple's `CaptureMTLDevice`, which forwards messages
/// at runtime but doesn't declare the methods in its class. See
/// <https://github.com/gfx-rs/wgpu/issues/10028>.
#[cfg(debug_assertions)]
pub(super) fn is_valid_objc_call(device: &ProtocolObject<dyn MTLDevice>, sel: Sel) -> bool {
    objc2::runtime::AnyObject::class(device.as_ref()).responds_to(sel)
}
#[cfg(not(debug_assertions))]
pub(super) fn is_valid_objc_call(_device: &ProtocolObject<dyn MTLDevice>, _sel: Sel) -> bool {
    true
}

/// Whether the render ICB probe may run on this device. Apple's paravirtual
/// device aborts the process instead of failing the probe, and on Macs with
/// Tier 1 argument buffers compiling the probe's ICB argument buffer aborts the
/// shader compiler.
fn render_icb_probe_allowed(
    is_virtual: bool,
    os_type: super::OsType,
    argument_buffers: Option<MTLArgumentBuffersTier>,
) -> bool {
    let tier1_mac =
        os_type == super::OsType::Macos && argument_buffers == Some(MTLArgumentBuffersTier::Tier1);
    !is_virtual && !tier1_mac
}

/// Maximum number of command buffers for `MTLCommandQueue`s that we create.
///
/// If a [new command buffer] is requested when Metal has run out of command
/// buffers, it waits indefinitely for one to become available. If the
/// outstanding command buffers are actively executing on the GPU, this will
/// happen relatively quickly. But if the outstanding command buffers will only
/// be recovered upon GC, and attempting to get a new command buffer prevents
/// forward progress towards that GC, there is a deadlock.
///
/// This is mostly a problem for the CTS, which frequently creates command
/// buffers that it does not submit. It is unclear how likely command buffer
/// exhaustion is in real applications.
///
/// This limit was increased from a previous value of 2048 for
/// <https://bugzilla.mozilla.org/show_bug.cgi?id=1971452>.
///
/// [new command buffer]: https://developer.apple.com/documentation/metal/mtlcommandqueue/makecommandbuffer()?language=objc
pub(super) const MAX_COMMAND_BUFFERS: usize = 4096;

/// "Maximum number of entries in the buffer argument table, per graphics or kernel function"
///
/// Vertex buffers are placed at the end of the table (highest indices),
/// counting down from MAX_BUFFERS - 1.
pub const MAX_BUFFERS: u32 = 31;

/// Create an `MTLLogState` that forwards shader `debugPrintf` messages to the
/// `log` crate, or the error reported by Metal if the log state could not be
/// created.
fn create_debug_printf_log_state(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Result<Retained<ProtocolObject<dyn MTLLogState>>, Retained<NSError>> {
    let log_desc = MTLLogStateDescriptor::new();
    log_desc.setLevel(MTLLogLevel::Debug);

    let log_state = device.newLogStateWithDescriptor_error(&log_desc)?;

    let handler = StackBlock::new(
        |_subsystem: *mut NSString,
         _category: *mut NSString,
         _level: MTLLogLevel,
         message: NonNull<NSString>| {
            // SAFETY: message is NonNull<NSString>.
            let message = unsafe { message.as_ref() }.to_string();
            log::info!("[shader debugPrintf] {message}");
        },
    );

    // SAFETY: addLogHandler copies the block, so we don't need to keep it alive.
    unsafe { log_state.addLogHandler(&handler) };

    Ok(log_state)
}

impl super::Adapter {
    pub(super) fn new(shared: Arc<super::AdapterShared>) -> Self {
        Self { shared }
    }
    pub fn raw_device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.shared.device
    }
}

impl crate::Adapter for super::Adapter {
    type A = super::Api;

    unsafe fn open(
        &self,
        features: wgt::Features,
        limits: &wgt::Limits,
        _memory_hints: &wgt::MemoryHints,
        _queue_family: u32,
    ) -> Result<crate::OpenDevice<super::Api>, crate::DeviceError> {
        autoreleasepool(|_| {
            #[cfg(debug_assertions)]
            {
                // Detect and warn if our feature detection may be degraded due to
                // the Metal capture device. See `is_valid_objc_call` and
                // <https://github.com/gfx-rs/wgpu/issues/10028>.
                use core::sync::atomic::{AtomicBool, Ordering};
                static MTL_DEBUG_DEVICES: &[&str] = &[
                    "CaptureMTLDevice",
                    // others...?
                ];
                static WARN_ONCE: AtomicBool = AtomicBool::new(false);
                let class = objc2::runtime::AnyObject::class(self.shared.device.as_ref())
                    .name()
                    .to_string_lossy();
                if let Some(class) = MTL_DEBUG_DEVICES.iter().find(|&&c| class == c) {
                    if !WARN_ONCE.fetch_or(true, Ordering::SeqCst) {
                        log::warn!(
                            "Metal debug device ({class}) detected. Some Metal features may \
                            be incorrectly detected as not supported. \
                            See <https://github.com/gfx-rs/wgpu/issues/10028>."
                        );
                    }
                }
            }

            let device = &self.shared.device;

            if self.shared.concurrent_compilation == wgt::MetalConcurrentCompilation::Enabled {
                self.shared.enable_concurrent_compilation();
            }

            let cq_desc = MTLCommandQueueDescriptor::new();
            // SAFETY: MAX_COMMAND_BUFFERS is a reasonable number of buffers.
            unsafe {
                cq_desc.setMaxCommandBufferCount(MAX_COMMAND_BUFFERS);
            }

            let use_debug_printf = features.contains(wgt::Features::DEBUG_PRINTF)
                && self.shared.private_caps.supports_debug_printf;
            self.shared
                .use_debug_printf
                .store(use_debug_printf, atomic::Ordering::Relaxed);

            if use_debug_printf {
                match create_debug_printf_log_state(device) {
                    Ok(log_state) => cq_desc.setLogState(Some(&log_state)),
                    Err(err) => log::warn!(
                        "Failed to create an MTLLogState, debugPrintf output will not be captured: {err:?}"
                    ),
                }
            }

            let queue = device.newCommandQueueWithDescriptor(&cq_desc).unwrap();

            // Acquiring the meaning of timestamp ticks is hard with Metal!
            // The only thing there is a method correlating cpu & gpu timestamps (`device.sample_timestamps`).
            // Users are supposed to call this method twice and calculate the difference,
            // see "Converting GPU Timestamps into CPU Time":
            // https://developer.apple.com/documentation/metal/gpu_counters_and_counter_sample_buffers/converting_gpu_timestamps_into_cpu_time
            // Not only does this mean we get an approximate value, this is as also *very slow*!
            // Chromium opted to solve this using a linear regression that they stop at some point
            // https://source.chromium.org/chromium/chromium/src/+/refs/heads/main:third_party/dawn/src/dawn/native/metal/DeviceMTL.mm;drc=76be2f9f117654f3fe4faa477b0445114fccedda;bpv=0;bpt=1;l=46
            // Generally, the assumption is that timestamp values aren't changing over time, after all all other APIs provide stable values.
            //
            // We should do as Chromium does for the general case, but this requires quite some state tracking
            // and doesn't even provide perfectly accurate values, especially at the start of the application when
            // we didn't have the chance to sample a lot of values just yet.
            //
            // So instead, we're doing the dangerous but easy thing and use our "knowledge" of timestamps
            // conversions on different devices, after all Metal isn't supported on that many ;)
            // Based on:
            // * https://github.com/gfx-rs/wgpu/pull/2528
            // * https://github.com/gpuweb/gpuweb/issues/1325#issuecomment-761041326
            let timestamp_period = if self.shared.device.name().to_string().starts_with("Intel") {
                83.333
            } else {
                // Known for Apple Silicon (at least M1 & M2, iPad Pro 2018) and AMD GPUs.
                1.0
            };

            let counters = Arc::<wgt::HalCounters>::default();
            let icb =
                super::icb::IcbContext::new(&self.shared, Arc::clone(&counters)).map(Arc::new);

            let queue = super::Queue {
                shared: Arc::new(QueueShared {
                    raw: queue,
                    command_buffer_created_not_submitted: atomic::AtomicUsize::new(0),
                    pending_waits: Mutex::new(Vec::new()),
                    pending_signals: Mutex::new(Vec::new()),
                    relay: OnceCell::new(),
                }),
                timestamp_period,
                icb: icb.clone(),
            };

            Ok(crate::OpenDevice {
                device: super::Device {
                    shared: Arc::clone(&self.shared),
                    features,
                    counters,
                    limits: limits.clone(),
                    icb,
                },
                queue,
            })
        })
    }

    unsafe fn texture_format_capabilities(
        &self,
        format: wgt::TextureFormat,
    ) -> crate::TextureFormatCapabilities {
        use crate::TextureFormatCapabilities as Tfc;
        use wgt::TextureFormat as Tf;

        let msl_version = self.shared.private_caps.msl_version;
        let pc = &self.shared.private_texture_format_caps;
        // Affected formats documented at:
        // https://developer.apple.com/documentation/metal/mtlreadwritetexturetier/mtlreadwritetexturetier1?language=objc
        // https://developer.apple.com/documentation/metal/mtlreadwritetexturetier/mtlreadwritetexturetier2?language=objc
        let (read_write_tier1_if, read_write_tier2_if) = match pc.read_write_texture_tier {
            MTLReadWriteTextureTier::TierNone => (Tfc::empty(), Tfc::empty()),
            MTLReadWriteTextureTier::Tier1 => (Tfc::STORAGE_READ_WRITE, Tfc::empty()),
            MTLReadWriteTextureTier::Tier2 => (Tfc::STORAGE_READ_WRITE, Tfc::STORAGE_READ_WRITE),
            // Unknown levels of support are likely higher than Tier 2.
            _ => (Tfc::STORAGE_READ_WRITE, Tfc::STORAGE_READ_WRITE),
        };
        let msaa_count = pc.sample_count_mask;

        let msaa_resolve_desktop_if = if pc.msaa_desktop {
            Tfc::MULTISAMPLE_RESOLVE
        } else {
            Tfc::empty()
        };
        let msaa_resolve_apple3x_if = if pc.msaa_desktop | pc.msaa_apple3 {
            Tfc::MULTISAMPLE_RESOLVE
        } else {
            Tfc::empty()
        };
        let is_not_apple1x = super::CapabilitiesQuery::supports_any(
            self.shared.device.as_ref(),
            &[
                MTLFeatureSet::iOS_GPUFamily2_v1,
                MTLFeatureSet::macOS_GPUFamily1_v1,
                MTLFeatureSet::tvOS_GPUFamily1_v1,
            ],
        );

        let image_atomic_if = if msl_version >= MTLLanguageVersion::Version3_1 {
            Tfc::STORAGE_ATOMIC
        } else {
            Tfc::empty()
        };

        let image_64_atomic_if =
            if pc.int64_atomics_min_max && msl_version >= MTLLanguageVersion::Version3_1 {
                Tfc::STORAGE_ATOMIC
            } else {
                Tfc::empty()
            };

        // Metal defined pixel format capabilities
        let all_caps = Tfc::SAMPLED_LINEAR
            | Tfc::STORAGE_WRITE_ONLY
            | Tfc::COLOR_ATTACHMENT
            | Tfc::COLOR_ATTACHMENT_BLEND
            | msaa_count
            | Tfc::MULTISAMPLE_RESOLVE;

        let extra = match format {
            Tf::R8Unorm | Tf::R16Float | Tf::Rgba8Unorm | Tf::Rgba16Float => {
                read_write_tier2_if | all_caps
            }
            Tf::R8Snorm | Tf::Rg8Snorm | Tf::Rgba8Snorm => {
                let mut flags = all_caps;
                flags.set(Tfc::MULTISAMPLE_RESOLVE, is_not_apple1x);
                flags
            }
            Tf::R8Uint
            | Tf::R8Sint
            | Tf::R16Uint
            | Tf::R16Sint
            | Tf::Rgba8Uint
            | Tf::Rgba8Sint
            | Tf::Rgba16Uint
            | Tf::Rgba16Sint => {
                read_write_tier2_if | Tfc::STORAGE_WRITE_ONLY | Tfc::COLOR_ATTACHMENT | msaa_count
            }
            Tf::R16Unorm
            | Tf::R16Snorm
            | Tf::Rg16Unorm
            | Tf::Rg16Snorm
            | Tf::Rgba16Unorm
            | Tf::Rgba16Snorm => {
                Tfc::SAMPLED_LINEAR
                    | Tfc::STORAGE_WRITE_ONLY
                    | Tfc::COLOR_ATTACHMENT
                    | Tfc::COLOR_ATTACHMENT_BLEND
                    | msaa_count
                    | msaa_resolve_desktop_if
            }
            Tf::Rg8Unorm | Tf::Rg16Float | Tf::Bgra8Unorm => all_caps,
            Tf::Rg8Uint | Tf::Rg8Sint => {
                Tfc::STORAGE_WRITE_ONLY | Tfc::COLOR_ATTACHMENT | msaa_count
            }
            Tf::R32Uint | Tf::R32Sint => {
                read_write_tier1_if
                    | Tfc::STORAGE_WRITE_ONLY
                    | Tfc::COLOR_ATTACHMENT
                    | msaa_count
                    | image_atomic_if
            }
            Tf::R32Float => {
                let flags = if pc.format_r32float_all {
                    all_caps
                } else {
                    Tfc::STORAGE_WRITE_ONLY
                        | Tfc::COLOR_ATTACHMENT
                        | Tfc::COLOR_ATTACHMENT_BLEND
                        | msaa_count
                };
                read_write_tier1_if | flags
            }
            Tf::Rg16Uint | Tf::Rg16Sint => {
                Tfc::STORAGE_WRITE_ONLY | Tfc::COLOR_ATTACHMENT | msaa_count
            }
            Tf::Rgba8UnormSrgb | Tf::Bgra8UnormSrgb => {
                let mut flags = all_caps;
                flags.set(Tfc::STORAGE_WRITE_ONLY, pc.format_rgba8_srgb_all);
                flags
            }
            Tf::Rgb10a2Uint => {
                let mut flags = Tfc::COLOR_ATTACHMENT | msaa_count;
                flags.set(Tfc::STORAGE_WRITE_ONLY, pc.format_rgb10a2_uint_write);
                flags
            }
            Tf::Rgb10a2Unorm => {
                let mut flags = all_caps;
                flags.set(Tfc::STORAGE_WRITE_ONLY, pc.format_rgb10a2_unorm_all);
                flags
            }
            Tf::Rg11b10Ufloat => {
                let mut flags = all_caps;
                flags.set(Tfc::STORAGE_WRITE_ONLY, pc.format_rg11b10_all);
                flags
            }
            Tf::R64Uint => {
                Tfc::COLOR_ATTACHMENT
                    | Tfc::STORAGE_WRITE_ONLY
                    | image_64_atomic_if
                    | read_write_tier1_if
            }
            Tf::Rg32Uint | Tf::Rg32Sint => {
                Tfc::COLOR_ATTACHMENT | Tfc::STORAGE_WRITE_ONLY | msaa_count
            }
            Tf::Rg32Float => {
                if pc.format_rg32float_all {
                    all_caps
                } else {
                    Tfc::STORAGE_WRITE_ONLY
                        | Tfc::COLOR_ATTACHMENT
                        | Tfc::COLOR_ATTACHMENT_BLEND
                        | msaa_count
                }
            }
            Tf::Rgba32Uint | Tf::Rgba32Sint => {
                read_write_tier2_if | Tfc::STORAGE_WRITE_ONLY | Tfc::COLOR_ATTACHMENT | msaa_count
            }
            Tf::Rgba32Float => {
                let mut flags =
                    read_write_tier2_if | Tfc::STORAGE_WRITE_ONLY | Tfc::COLOR_ATTACHMENT;
                if pc.format_rgba32float_all {
                    flags |= all_caps
                } else if pc.msaa_apple7 {
                    flags |= msaa_count
                };
                flags
            }
            Tf::Stencil8 => {
                all_caps | Tfc::DEPTH_STENCIL_ATTACHMENT | msaa_count | msaa_resolve_apple3x_if
            }
            Tf::Depth16Unorm => {
                if pc.format_depth16unorm {
                    let mut flags =
                        Tfc::DEPTH_STENCIL_ATTACHMENT | msaa_count | msaa_resolve_apple3x_if;
                    if pc.format_depth16unorm_filter {
                        flags |= Tfc::SAMPLED_LINEAR;
                    }
                    flags
                } else {
                    return Tfc::empty();
                }
            }
            Tf::Depth32Float | Tf::Depth32FloatStencil8 => {
                let mut flags =
                    Tfc::DEPTH_STENCIL_ATTACHMENT | msaa_count | msaa_resolve_apple3x_if;
                if pc.format_depth32float_filter {
                    flags |= Tfc::SAMPLED_LINEAR
                }
                flags
            }
            Tf::Depth24Plus | Tf::Depth24PlusStencil8 => {
                let mut flags = Tfc::DEPTH_STENCIL_ATTACHMENT | msaa_count;
                if pc.format_depth24_stencil8 {
                    flags |= Tfc::SAMPLED_LINEAR | Tfc::MULTISAMPLE_RESOLVE
                } else {
                    flags |= msaa_resolve_apple3x_if;
                    if pc.format_depth32float_filter {
                        flags |= Tfc::SAMPLED_LINEAR
                    }
                }
                flags
            }
            Tf::NV12 | Tf::P010 => {
                let plane_caps = |aspect| unsafe {
                    self.texture_format_capabilities(format.aspect_specific_format(aspect).unwrap())
                };
                return plane_caps(wgt::TextureAspect::Plane0)
                    & plane_caps(wgt::TextureAspect::Plane1)
                    & (Tfc::VALID_FOR_MULTI_PLANAR | Tfc::COPY_SRC | Tfc::COPY_DST);
            }
            Tf::Rgb9e5Ufloat => {
                if pc.msaa_apple3 {
                    all_caps
                } else if pc.msaa_desktop {
                    Tfc::SAMPLED_LINEAR
                } else {
                    Tfc::SAMPLED_LINEAR
                        | Tfc::COLOR_ATTACHMENT
                        | Tfc::COLOR_ATTACHMENT_BLEND
                        | msaa_count
                        | Tfc::MULTISAMPLE_RESOLVE
                }
            }
            Tf::Bc1RgbaUnorm
            | Tf::Bc1RgbaUnormSrgb
            | Tf::Bc2RgbaUnorm
            | Tf::Bc2RgbaUnormSrgb
            | Tf::Bc3RgbaUnorm
            | Tf::Bc3RgbaUnormSrgb
            | Tf::Bc4RUnorm
            | Tf::Bc4RSnorm
            | Tf::Bc5RgUnorm
            | Tf::Bc5RgSnorm
            | Tf::Bc6hRgbUfloat
            | Tf::Bc6hRgbFloat
            | Tf::Bc7RgbaUnorm
            | Tf::Bc7RgbaUnormSrgb => {
                if pc.format_bc {
                    Tfc::SAMPLED_LINEAR
                } else {
                    Tfc::empty()
                }
            }
            Tf::Etc2Rgb8Unorm
            | Tf::Etc2Rgb8UnormSrgb
            | Tf::Etc2Rgb8A1Unorm
            | Tf::Etc2Rgb8A1UnormSrgb
            | Tf::Etc2Rgba8Unorm
            | Tf::Etc2Rgba8UnormSrgb
            | Tf::EacR11Unorm
            | Tf::EacR11Snorm
            | Tf::EacRg11Unorm
            | Tf::EacRg11Snorm => {
                if pc.format_eac_etc {
                    Tfc::SAMPLED_LINEAR
                } else {
                    Tfc::empty()
                }
            }
            Tf::Astc {
                block: _,
                channel: _,
            } => {
                if pc.format_astc || pc.format_astc_hdr {
                    Tfc::SAMPLED_LINEAR
                } else {
                    Tfc::empty()
                }
            }
        };

        Tfc::COPY_SRC | Tfc::COPY_DST | Tfc::SAMPLED | Tfc::STORAGE_READ_ONLY | extra
    }

    unsafe fn surface_capabilities(
        &self,
        surface: &super::Surface,
    ) -> Option<crate::SurfaceCapabilities> {
        // `CAMetalLayer` color-matches layer contents to whatever display the
        // window is on, with the compositor tone-mapping where needed, so
        // Display-P3 and HDR (PQ/HLG) color spaces work regardless of the
        // physical display's gamut and are not gated on it here.
        let format_caps = |format: wgt::TextureFormat| {
            let mut color_spaces = wgt::SurfaceColorSpaces::SRGB
                | wgt::SurfaceColorSpaces::DISPLAY_P3
                | wgt::SurfaceColorSpaces::PASS_THROUGH;
            if format == wgt::TextureFormat::Rgba16Float {
                // `Rgba16Float` enables Metal's extended dynamic range, in both
                // linear (scRGB) and encoded (extended nonlinear sRGB) form,
                // for the BT.709 and Display-P3 gamuts.
                color_spaces |= wgt::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR
                    | wgt::SurfaceColorSpaces::EXTENDED_SRGB;
                // `kCGColorSpaceExtendedDisplayP3` only exists on macOS 11.0+/
                // iOS 14.0+, so gate it like the BT.2100 spaces below.
                if available!(macos = 11.0, ios = 14.0, tvos = 14.0, visionos = 1.0) {
                    color_spaces |= wgt::SurfaceColorSpaces::EXTENDED_DISPLAY_P3;
                }
            }
            // PQ/HLG only on the >=10-bit formats: 8-bit PQ would result in unusable
            // banding. The ITUR_2100 color space constants require
            // macOS 11.0/iOS 14.0.
            if matches!(
                format,
                wgt::TextureFormat::Rgba16Float | wgt::TextureFormat::Rgb10a2Unorm
            ) && available!(macos = 11.0, ios = 14.0, tvos = 14.0, visionos = 1.0)
            {
                color_spaces |=
                    wgt::SurfaceColorSpaces::BT2100_PQ | wgt::SurfaceColorSpaces::BT2100_HLG;
            }
            wgt::SurfaceFormatCapabilities {
                format,
                color_spaces,
            }
        };
        let mut formats = vec![
            format_caps(wgt::TextureFormat::Bgra8Unorm),
            format_caps(wgt::TextureFormat::Bgra8UnormSrgb),
            format_caps(wgt::TextureFormat::Rgba16Float),
        ];
        if self
            .shared
            .private_texture_format_caps
            .format_rgb10a2_unorm_all
        {
            formats.push(format_caps(wgt::TextureFormat::Rgb10a2Unorm));
        }

        Some(crate::SurfaceCapabilities {
            formats,
            // We use this here to govern the maximum number of drawables + 1.
            // See https://developer.apple.com/documentation/quartzcore/cametallayer/maximumdrawablecount
            maximum_frame_latency: if available!(
                macos = 10.13.2,
                ios = 11.2,
                tvos = 11.2,
                visionos = 1.0
            ) {
                1..=2
            } else {
                // 3 is the default value for maximum drawables in `CAMetalLayer` documentation
                // iOS 10.3 was tested to use 3 on iphone5s
                2..=2
            },
            // We enable Immediate mode using `-[CAMetalLayer setDisplaySyncEnabled: false]`.
            present_modes: if OsFeatures::display_sync() {
                vec![wgt::PresentMode::Fifo, wgt::PresentMode::Immediate]
            } else {
                vec![wgt::PresentMode::Fifo]
            },
            composite_alpha_modes: vec![
                wgt::CompositeAlphaMode::Opaque,
                wgt::CompositeAlphaMode::PreMultiplied,
            ],

            current_extent: Some(surface.dimensions()),
            usage: wgt::TextureUses::COLOR_TARGET
                | wgt::TextureUses::COPY_SRC
                | wgt::TextureUses::COPY_DST
                | wgt::TextureUses::STORAGE_READ_ONLY
                | wgt::TextureUses::STORAGE_WRITE_ONLY
                | wgt::TextureUses::STORAGE_READ_WRITE,
        })
    }

    unsafe fn surface_display_hdr_info(
        &self,
        surface: &super::Surface,
    ) -> Option<wgt::DisplayHdrInfo> {
        surface.display_hdr_info()
    }

    unsafe fn get_presentation_timestamp(&self) -> wgt::PresentationTimestamp {
        let timestamp = self.shared.presentation_timer.get_timestamp_ns();

        wgt::PresentationTimestamp(timestamp)
    }

    fn get_ordered_buffer_usages(&self) -> wgt::BufferUses {
        wgt::BufferUses::INCLUSIVE | wgt::BufferUses::MAP_WRITE
    }

    // Don't put barriers between inclusive uses
    fn get_ordered_texture_usages(&self) -> wgt::TextureUses {
        wgt::TextureUses::INCLUSIVE
            | wgt::TextureUses::COLOR_TARGET
            | wgt::TextureUses::DEPTH_WRITE
            | wgt::TextureUses::STENCIL_WRITE
    }
}

const RESOURCE_HEAP_SUPPORT: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily1_v3,
    MTLFeatureSet::tvOS_GPUFamily1_v2,
    MTLFeatureSet::macOS_GPUFamily1_v3,
];

const MUTABLE_COMPARISON_SAMPLER_SUPPORT: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily3_v1,
    MTLFeatureSet::macOS_GPUFamily1_v1,
];

const SAMPLER_CLAMP_TO_BORDER_SUPPORT: &[MTLFeatureSet] = &[MTLFeatureSet::macOS_GPUFamily1_v2];

const ASTC_PIXEL_FORMAT_FEATURES: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily2_v1,
    MTLFeatureSet::tvOS_GPUFamily1_v1,
];

const ANY8_UNORM_SRGB_ALL: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily2_v3,
    MTLFeatureSet::tvOS_GPUFamily1_v2,
];

const ANY8_SNORM_RESOLVE: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily2_v1,
    MTLFeatureSet::tvOS_GPUFamily1_v1,
    MTLFeatureSet::macOS_GPUFamily1_v1,
];

const RGBA8_SRGB: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily2_v3,
    MTLFeatureSet::tvOS_GPUFamily1_v2,
];

const RGB10A2UNORM_ALL: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily3_v1,
    MTLFeatureSet::tvOS_GPUFamily2_v1,
    MTLFeatureSet::macOS_GPUFamily1_v1,
];

const RGB10A2UINT_WRITE: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily3_v1,
    MTLFeatureSet::tvOS_GPUFamily2_v1,
    MTLFeatureSet::macOS_GPUFamily1_v1,
];

const RG11B10FLOAT_ALL: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily3_v1,
    MTLFeatureSet::tvOS_GPUFamily2_v1,
    MTLFeatureSet::macOS_GPUFamily1_v1,
];

const RGB9E5FLOAT_ALL: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily3_v1,
    MTLFeatureSet::tvOS_GPUFamily2_v1,
];

const BGR10A2_ALL: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily1_v4,
    MTLFeatureSet::tvOS_GPUFamily1_v3,
    MTLFeatureSet::macOS_GPUFamily2_v1,
];

/// "Indirect draw & dispatch arguments" in the Metal feature set tables.
///
/// The live tables at
/// <https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf> are
/// revised in place and current revisions are organized by `MTLGPUFamily`, so
/// they no longer carry the per-`MTLFeatureSet` rows these constants encode.
/// For an auditable source of the values below, use the archived revision that
/// still lists them:
/// <https://web.archive.org/web/20210421214844/https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf>
/// - "Indirect draw & dispatch arguments": iOS GPUFamily3 v1, tvOS GPUFamily2 v1, macOS GPUFamily1 v1
const INDIRECT_DRAW_DISPATCH_SUPPORT: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily3_v1,
    MTLFeatureSet::tvOS_GPUFamily2_v1,
    MTLFeatureSet::macOS_GPUFamily1_v1,
];

/// "Base vertex/instance drawing" in the Metal feature set tables
///
/// in our terms, `base_vertex` and `first_instance` must be 0
///
/// Same table as [`INDIRECT_DRAW_DISPATCH_SUPPORT`]; the
/// "Base vertex/instance drawing" row lists the identical feature sets
/// (iOS GPUFamily3 v1, tvOS GPUFamily2 v1, macOS GPUFamily1 v1), which is why
/// this aliases that constant rather than repeating it.
const BASE_VERTEX_FIRST_INSTANCE_SUPPORT: &[MTLFeatureSet] = INDIRECT_DRAW_DISPATCH_SUPPORT;

const TEXTURE_CUBE_ARRAY_SUPPORT: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily4_v1,
    MTLFeatureSet::tvOS_GPUFamily1_v2,
    MTLFeatureSet::macOS_GPUFamily1_v1,
];

const DUAL_SOURCE_BLEND_SUPPORT: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily1_v4,
    MTLFeatureSet::tvOS_GPUFamily1_v3,
    MTLFeatureSet::macOS_GPUFamily1_v2,
];

const LAYERED_RENDERING_SUPPORT: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily5_v1,
    MTLFeatureSet::macOS_GPUFamily1_v1,
    MTLFeatureSet::macOS_GPUFamily2_v1,
];

const FUNCTION_SPECIALIZATION_SUPPORT: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily1_v3,
    MTLFeatureSet::tvOS_GPUFamily1_v2,
    MTLFeatureSet::macOS_GPUFamily1_v2,
];

const DEPTH_CLIP_MODE: &[MTLFeatureSet] = &[
    MTLFeatureSet::iOS_GPUFamily4_v1,
    MTLFeatureSet::tvOS_GPUFamily1_v3,
    MTLFeatureSet::macOS_GPUFamily1_v1,
];

// Legacy drivers on patched macOS installations can ship an older Metal compiler.
#[allow(deprecated)]
const MSL_VERSIONS: &[MTLLanguageVersion] = &[
    MTLLanguageVersion::Version4_0,
    MTLLanguageVersion::Version3_2,
    MTLLanguageVersion::Version3_1,
    MTLLanguageVersion::Version3_0,
    MTLLanguageVersion::Version2_4,
    MTLLanguageVersion::Version2_3,
    MTLLanguageVersion::Version2_2,
    MTLLanguageVersion::Version2_1,
    MTLLanguageVersion::Version2_0,
    MTLLanguageVersion::Version1_2,
    MTLLanguageVersion::Version1_1,
    MTLLanguageVersion::Version1_0,
];

#[allow(deprecated)]
fn metal_language_version(version: wgt::MetalShadingLanguageVersion) -> MTLLanguageVersion {
    match version {
        wgt::MetalShadingLanguageVersion::Version1_0 => MTLLanguageVersion::Version1_0,
        wgt::MetalShadingLanguageVersion::Version1_1 => MTLLanguageVersion::Version1_1,
        wgt::MetalShadingLanguageVersion::Version1_2 => MTLLanguageVersion::Version1_2,
        wgt::MetalShadingLanguageVersion::Version2_0 => MTLLanguageVersion::Version2_0,
        wgt::MetalShadingLanguageVersion::Version2_1 => MTLLanguageVersion::Version2_1,
        wgt::MetalShadingLanguageVersion::Version2_2 => MTLLanguageVersion::Version2_2,
        wgt::MetalShadingLanguageVersion::Version2_3 => MTLLanguageVersion::Version2_3,
        wgt::MetalShadingLanguageVersion::Version2_4 => MTLLanguageVersion::Version2_4,
        wgt::MetalShadingLanguageVersion::Version3_0 => MTLLanguageVersion::Version3_0,
        wgt::MetalShadingLanguageVersion::Version3_1 => MTLLanguageVersion::Version3_1,
        wgt::MetalShadingLanguageVersion::Version3_2 => MTLLanguageVersion::Version3_2,
        wgt::MetalShadingLanguageVersion::Version4_0 => MTLLanguageVersion::Version4_0,
    }
}

fn select_msl_version(
    os_version: MTLLanguageVersion,
    options: &wgt::MetalBackendOptions,
    oclp_root_patched: bool,
    mut compile: impl FnMut(MTLLanguageVersion) -> bool,
) -> Option<MTLLanguageVersion> {
    if let Some(version) = options.msl_version {
        let version = metal_language_version(version);
        return (version <= os_version).then_some(version);
    }
    if !(options.probe_msl_version || oclp_root_patched) {
        return Some(os_version);
    }
    MSL_VERSIONS
        .iter()
        .copied()
        .find(|&version| version <= os_version && compile(version))
}

impl super::CapabilitiesQuery {
    fn supports_any(raw: &ProtocolObject<dyn MTLDevice>, features_sets: &[MTLFeatureSet]) -> bool {
        features_sets
            .iter()
            .cloned()
            .any(|x| raw.supportsFeatureSet(x))
    }

    /// Query the capabilities of the device.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Self {
        Self::query(device, &wgt::MetalBackendOptions::default(), false).unwrap()
    }

    pub(super) fn query(
        device: &ProtocolObject<dyn MTLDevice>,
        options: &wgt::MetalBackendOptions,
        oclp_root_patched: bool,
    ) -> Option<Self> {
        // There are four different OSes we can target: macOS, iOS, tvOS and
        // visionOS. This can be detected using `cfg!(target_os = "ios")`, or
        // more conveniently using the `available!(...)` macro, which also
        // checks that the OS version that the binary is currently running on
        // is higher than or equal to the specified version.
        //
        // Along with the different OSes, there is also two other modes that
        // applications can run in: the Simulator, and Mac Catalyst. This can
        // be detected using `cfg!(target_abi = "sim")` or
        // `cfg!(target_env = "macabi")`.
        //
        // Finally, iOS applications can be run on macOS and visionOS directly
        // using the "Designed for iPad" mode. This cannot be detected at
        // compile-time.
        //
        // All of this means that it only makes sense to use `cfg!(...)` and
        // `available!(...)` in here to check which Metal APIs are available;
        // we cannot rely on it for knowing properties of the device. For
        // that, we'll want to use `supportsFeatureSet` or `supportsFamily`.
        //
        // See the following link for further details:
        // https://developer.apple.com/documentation/metal/developing-metal-apps-that-run-in-simulator

        let version = NSProcessInfo::processInfo().operatingSystemVersion();
        let os_type = super::OsType::new(version, device);

        let family_check = available!(
            macos = 10.15,
            ios = 13.0,
            tvos = 13.0,
            watchos = 11.0,
            visionos = 1.0
        );
        let metal3 = family_check && device.supportsFamily(MTLGPUFamily::Metal3);
        let metal4 = family_check && device.supportsFamily(MTLGPUFamily::Metal4);
        let mut sample_count_mask = crate::TextureFormatCapabilities::MULTISAMPLE_X4; // 1 and 4 samples are supported on all devices
        if device.supportsTextureSampleCount(2) {
            sample_count_mask |= crate::TextureFormatCapabilities::MULTISAMPLE_X2;
        }
        if device.supportsTextureSampleCount(8) {
            sample_count_mask |= crate::TextureFormatCapabilities::MULTISAMPLE_X8;
        }
        if device.supportsTextureSampleCount(16) {
            sample_count_mask |= crate::TextureFormatCapabilities::MULTISAMPLE_X16;
        }

        let rw_texture_tier = if available!(
            macos = 10.13,
            ios = 11.0,
            tvos = 11.0,
            watchos = 11.0,
            visionos = 1.0
        ) {
            device.readWriteTextureSupport()
        } else if available!(macos = 10.12) {
            if Self::supports_any(device, &[MTLFeatureSet::macOS_ReadWriteTextureTier2]) {
                MTLReadWriteTextureTier::Tier2
            } else {
                MTLReadWriteTextureTier::Tier1
            }
        } else {
            MTLReadWriteTextureTier::TierNone
        };

        let mut timestamp_query_support = TimestampQuerySupport::empty();
        if available!(
            macos = 11.0,
            ios = 14.0,
            tvos = 14.0,
            watchos = 11.0,
            visionos = 1.0
        ) && device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary)
        {
            // If we don't support at stage boundary, don't support anything else.
            timestamp_query_support.insert(TimestampQuerySupport::STAGE_BOUNDARIES);

            if device.supportsCounterSampling(MTLCounterSamplingPoint::AtDrawBoundary) {
                timestamp_query_support.insert(TimestampQuerySupport::ON_RENDER_ENCODER);
            }
            if device.supportsCounterSampling(MTLCounterSamplingPoint::AtDispatchBoundary) {
                timestamp_query_support.insert(TimestampQuerySupport::ON_COMPUTE_ENCODER);
            }
            if device.supportsCounterSampling(MTLCounterSamplingPoint::AtBlitBoundary) {
                timestamp_query_support.insert(TimestampQuerySupport::ON_BLIT_ENCODER);
            }
            // `TimestampQuerySupport::INSIDE_WGPU_PASSES` emerges from the other flags.
        }

        let argument_buffers = available!(
            macos = 10.13,
            ios = 11.0,
            tvos = 11.0,
            watchos = 11.0,
            visionos = 1.0
        )
        .then(|| device.argumentBuffersSupport());

        let os_msl_version = if available!(
            macos = 26.0,
            ios = 26.0,
            tvos = 26.0,
            watchos = 26.0,
            visionos = 26.0
        ) {
            MTLLanguageVersion::Version4_0
        } else if available!(
            macos = 15.0,
            ios = 18.0,
            tvos = 18.0,
            watchos = 11.0,
            visionos = 2.0
        ) {
            MTLLanguageVersion::Version3_2
        } else if available!(
            macos = 14.0,
            ios = 17.0,
            tvos = 17.0,
            watchos = 10.0,
            visionos = 1.0
        ) {
            MTLLanguageVersion::Version3_1
        } else if available!(macos = 13.0, ios = 16.0, tvos = 16.0, visionos = 1.0) {
            MTLLanguageVersion::Version3_0
        } else if available!(macos = 12.0, ios = 15.0, tvos = 15.0, visionos = 1.0) {
            MTLLanguageVersion::Version2_4
        } else if available!(macos = 11.0, ios = 14.0, tvos = 14.0, visionos = 1.0) {
            MTLLanguageVersion::Version2_3
        } else if available!(macos = 10.15, ios = 13.0, tvos = 13.0, visionos = 1.0) {
            MTLLanguageVersion::Version2_2
        } else if available!(macos = 10.14, ios = 12.0, tvos = 12.0, visionos = 1.0) {
            MTLLanguageVersion::Version2_1
        } else if available!(macos = 10.13, ios = 11.0, tvos = 11.0, visionos = 1.0) {
            MTLLanguageVersion::Version2_0
        } else if available!(macos = 10.12, ios = 10.0, tvos = 10.0, visionos = 1.0) {
            MTLLanguageVersion::Version1_2
        } else if available!(macos = 10.11, ios = 9.0, tvos = 9.0, visionos = 1.0) {
            MTLLanguageVersion::Version1_1
        } else {
            MTLLanguageVersion::Version1_0
        };

        let Some(msl_version) =
            select_msl_version(os_msl_version, options, oclp_root_patched, |version| {
                let source = ns_string!("kernel void wgpu_msl_probe() {}");
                let compile_options = MTLCompileOptions::new();
                compile_options.setLanguageVersion(version);
                device
                    .newLibraryWithSource_options_error(source, Some(&compile_options))
                    .is_ok()
            })
        else {
            if let Some(version) = options.msl_version {
                log::warn!(
                    "Skipping Metal adapter {:?}: requested MSL {version:?} exceeds OS maximum {os_msl_version:?}",
                    device.name()
                );
            } else {
                log::warn!(
                    "Skipping Metal adapter {:?}: the compiler rejected every MSL version up to {os_msl_version:?}",
                    device.name()
                );
            }
            return None;
        };
        if options.msl_version.is_none() && msl_version < os_msl_version {
            log::warn!(
                "Metal adapter {:?}: using MSL {msl_version:?} instead of OS maximum {os_msl_version:?}",
                device.name()
            );
        }

        let is_virtual = device.name().to_string().to_lowercase().contains("virtual");

        // Static preconditions for lowering multi-draws to render ICBs. The
        // `available!` floor is the API availability of the two selectors the
        // path depends on -- hazard-tracked `useResource:` and
        // `inheritPipelineState` -- not a hardware claim:
        // <https://developer.apple.com/documentation/metal/mtlindirectcommandbufferdescriptor/inheritpipelinestate>
        //
        // Whether a device actually executes GPU-generated render ICBs is not
        // something Apple's feature tables predict: iOS/iPadOS/tvOS 17.x fail
        // where the same hardware on 18 passes, and A10X only works with
        // command generation hoisted out of the render pass. The real gate is
        // therefore a runtime probe that executes a one-draw ICB and reads the
        // pixel back. It runs in `Adapter::open` (see `icb::IcbContext::new`),
        // so recording never stalls on it, and not at all under
        // `STRICT_WEBGPU_COMPLIANCE`, which clears this cap in
        // `AdapterShared::new`.
        //
        // No feature or downlevel flag depends on the probe: multi-draws are
        // exposed exactly as they were before ICBs existed, and a failed probe
        // only means they keep taking the per-draw indirect loop. The probe
        // chooses a lowering, never a capability.
        //
        // Devices that crash on the probe instead of failing it are excluded up
        // front; see `render_icb_probe_allowed`.
        let probe_allowed = render_icb_probe_allowed(is_virtual, os_type, argument_buffers);
        let indirect_command_buffers_rendering = probe_allowed
            // MTLSimDevice aborts on `newIndirectCommandBufferWithDescriptor`
            && !cfg!(target_abi = "sim")
            // 32-bit watchOS aborts instead of failing the probe
            && !cfg!(all(target_os = "watchos", target_pointer_width = "32"))
            && available!(
                macos = 10.15,
                ios = 13.0,
                tvos = 13.0,
                watchos = 11.0,
                visionos = 1.0
            )
            && is_valid_objc_call(
                device,
                sel!(newIndirectCommandBufferWithDescriptor:maxCommandCount:options:),
            );
        // Mesh ICBs are gated far more conservatively: their execution has
        // only been verified by readback on macOS 26 / Apple9. Every other
        // combination takes the per-draw path until it can be verified the
        // same way.
        //
        // Metal's shader validation layer (MTL_SHADER_VALIDATION=1) makes
        // GPU-generated mesh commands execute without drawing anything on
        // that combination while the API debug layer is off; the same
        // commands draw correctly without it. Keep that in mind before
        // blaming this path for an empty attachment under a debugger.
        let indirect_command_buffers_mesh = indirect_command_buffers_rendering
            && os_type == super::OsType::Macos
            && available!(macos = 26.0)
            && device.supportsFamily(MTLGPUFamily::Apple9);
        // `optimizeIndirectCommandBuffer` halves ICB execution time on Apple3
        // (A10X) and costs 5-10% of a frame on every Apple4-or-later GPU
        // measured (A12, A14, A18 Pro, M4 Max), so it is kept only where it has
        // not been measured to lose: Apple3 and GPUs outside the Apple families.
        let indirect_command_buffers_optimize =
            !(family_check && device.supportsFamily(MTLGPUFamily::Apple4));

        // The feature set tables have no watchOS entries. S8-class watches on
        // watchOS 11 are the verified floor for indirect drawing.
        let watchos_indirect_drawing =
            available!(watchos = 11.0) && device.supportsFamily(MTLGPUFamily::Apple5);

        let mesh_shaders = msl_version >= MTLLanguageVersion::Version3_0
                && family_check
                && (device.supportsFamily(MTLGPUFamily::Metal3)
                    || device.supportsFamily(MTLGPUFamily::Apple7)
                    || device.supportsFamily(MTLGPUFamily::Mac2))
                    // Mesh shaders don't work on virtual devices even if they should be supported. CI thing
                && !is_virtual;

        Some(Self {
            msl_version,
            // macOS 10.11 doesn't support read-write resources
            fragment_rw_storage: msl_version >= MTLLanguageVersion::Version1_2
                && available!(
                    macos = 10.12,
                    ios = 8.0,
                    tvos = 8.0,
                    watchos = 10.0,
                    visionos = 1.0
                ),
            read_write_texture_tier: if msl_version >= MTLLanguageVersion::Version1_2 {
                rw_texture_tier
            } else {
                MTLReadWriteTextureTier::TierNone
            },
            msaa_desktop: os_type == super::OsType::Macos,
            msaa_apple3: (family_check && device.supportsFamily(MTLGPUFamily::Apple3))
                || device.supportsFeatureSet(MTLFeatureSet::iOS_GPUFamily3_v4),
            msaa_apple7: family_check && device.supportsFamily(MTLGPUFamily::Apple7),
            resource_heaps: Self::supports_any(device, RESOURCE_HEAP_SUPPORT),
            argument_buffers,
            mutable_comparison_samplers: Self::supports_any(
                device,
                MUTABLE_COMPARISON_SAMPLER_SUPPORT,
            ),
            sampler_clamp_to_border: Self::supports_any(device, SAMPLER_CLAMP_TO_BORDER_SUPPORT),
            indirect_draw_dispatch: Self::supports_any(device, INDIRECT_DRAW_DISPATCH_SUPPORT)
                || watchos_indirect_drawing
                || cfg!(target_abi = "sim"),
            indirect_command_buffers_rendering,
            indirect_command_buffers_mesh,
            indirect_command_buffers_optimize,
            base_vertex_first_instance_drawing: (Self::supports_any(
                device,
                BASE_VERTEX_FIRST_INSTANCE_SUPPORT,
            ) || watchos_indirect_drawing)
                && msl_version >= MTLLanguageVersion::Version1_2,
            dual_source_blending: Self::supports_any(device, DUAL_SOURCE_BLEND_SUPPORT),
            low_power: os_type != super::OsType::Macos || device.isLowPower(),
            headless: os_type == super::OsType::Macos && device.isHeadless(),
            layered_rendering: Self::supports_any(device, LAYERED_RENDERING_SUPPORT),
            function_specialization: Self::supports_any(device, FUNCTION_SPECIALIZATION_SUPPORT),
            depth_clip_mode: Self::supports_any(device, DEPTH_CLIP_MODE),
            texture_cube_array: Self::supports_any(device, TEXTURE_CUBE_ARRAY_SUPPORT),
            supports_float_filtering: os_type == super::OsType::Macos
                || (available!(macos = 11.0, ios = 14.0, tvos = 16.0, visionos = 1.0)
                    && is_valid_objc_call(device, sel!(supports32BitFloatFiltering))
                    && device.supports32BitFloatFiltering()),
            format_depth24_stencil8: os_type == super::OsType::Macos
                && device.isDepth24Stencil8PixelFormatSupported(),
            format_depth32_stencil8_filter: os_type == super::OsType::Macos,
            format_depth32_stencil8_none: os_type != super::OsType::Macos,
            format_min_srgb_channels: if os_type == super::OsType::Macos {
                4
            } else {
                1
            },
            format_b5: os_type != super::OsType::Macos,
            format_bc: os_type == super::OsType::Macos
                || (available!(macos = 11.0, ios = 16.4, tvos = 16.4, visionos = 1.0)
                    && is_valid_objc_call(device, sel!(supportsBCTextureCompression))
                    && device.supportsBCTextureCompression()),
            format_eac_etc: os_type != super::OsType::Macos
                // M1 in macOS supports EAC/ETC2
                || (family_check && device.supportsFamily(MTLGPUFamily::Apple7)),
            // A8(Apple2) and later always support ASTC pixel formats
            format_astc: (family_check && device.supportsFamily(MTLGPUFamily::Apple2))
                || Self::supports_any(device, ASTC_PIXEL_FORMAT_FEATURES),
            // A13(Apple6) M1(Apple7) and later always support HDR ASTC pixel formats
            format_astc_hdr: family_check && device.supportsFamily(MTLGPUFamily::Apple6),
            // Apple3 and later supports compressed volume texture formats including ASTC Sliced 3D
            format_astc_3d: family_check && device.supportsFamily(MTLGPUFamily::Apple3),
            format_any8_unorm_srgb_all: Self::supports_any(device, ANY8_UNORM_SRGB_ALL),
            format_any8_unorm_srgb_no_write: !Self::supports_any(device, ANY8_UNORM_SRGB_ALL)
                && os_type != super::OsType::Macos,
            format_any8_snorm_all: Self::supports_any(device, ANY8_SNORM_RESOLVE),
            format_r16_norm_all: os_type == super::OsType::Macos,
            // No devices support r32's all capabilities
            format_r32_all: false,
            // All devices support r32's write capability
            format_r32_no_write: false,
            // iOS support r32float's write capability, macOS support r32float's all capabilities
            format_r32float_no_write_no_filter: false,
            // Only iOS doesn't support r32float's filter  capability
            format_r32float_no_filter: os_type != super::OsType::Macos,
            format_r32float_all: os_type == super::OsType::Macos,
            format_rgba8_srgb_all: Self::supports_any(device, RGBA8_SRGB),
            format_rgba8_srgb_no_write: !Self::supports_any(device, RGBA8_SRGB),
            format_rgb10a2_unorm_all: Self::supports_any(device, RGB10A2UNORM_ALL),
            format_rgb10a2_unorm_no_write: !Self::supports_any(device, RGB10A2UNORM_ALL),
            format_rgb10a2_uint_write: Self::supports_any(device, RGB10A2UINT_WRITE),
            format_rg11b10_all: Self::supports_any(device, RG11B10FLOAT_ALL),
            format_rg11b10_no_write: !Self::supports_any(device, RG11B10FLOAT_ALL),
            format_rgb9e5_all: Self::supports_any(device, RGB9E5FLOAT_ALL),
            format_rgb9e5_no_write: !Self::supports_any(device, RGB9E5FLOAT_ALL)
                && os_type != super::OsType::Macos,
            format_rgb9e5_filter_only: os_type == super::OsType::Macos,
            format_rg32_color: true,
            format_rg32_color_write: true,
            // Only macOS support rg32float's all capabilities
            format_rg32float_all: os_type == super::OsType::Macos,
            // All devices support rg32float's color + blend capabilities
            format_rg32float_color_blend: true,
            // Only iOS doesn't support rg32float's filter
            format_rg32float_no_filter: os_type != super::OsType::Macos,
            format_rgba32int_color: true,
            // All devices support rgba32uint and rgba32sint's color + write capabilities
            format_rgba32int_color_write: true,
            format_rgba32float_color: true,
            // All devices support rgba32float's color + write capabilities
            format_rgba32float_color_write: true,
            // Only macOS support rgba32float's all capabilities
            format_rgba32float_all: os_type == super::OsType::Macos,
            // https://developer.apple.com/documentation/metal/mtlpixelformat/depth16unorm
            format_depth16unorm: available!(macos = 10.12, ios = 13.0, tvos = 13.0, visionos = 1.0),
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=12
            format_depth16unorm_filter: family_check
                && (metal3
                    || device.supportsFamily(MTLGPUFamily::Apple3)
                    || device.supportsFamily(MTLGPUFamily::Mac2)),
            format_depth32float_filter: os_type == super::OsType::Macos,
            format_depth32float_none: os_type != super::OsType::Macos,
            format_bgr10a2_all: Self::supports_any(device, BGR10A2_ALL),
            format_bgr10a2_no_write: !Self::supports_any(device, BGR10A2_ALL),
            // "Maximum number of entries in the texture argument table, per graphics or kernel function"
            // The tuple is (sampled, storage).
            // The default limit split in WebGPU is 80%-20%.
            //  - The default maxSampledTexturesPerShaderStage in WebGPU is 16.
            //  - The default maxStorageTexturesPerShaderStage in WebGPU is 4.
            // Use a split of 75%-25% which can exactly split 128 and 96.
            max_textures_per_stage: if os_type == super::OsType::Macos
                || (family_check && device.supportsFamily(MTLGPUFamily::Apple6))
            {
                (96, 32) // 128
            } else if family_check && device.supportsFamily(MTLGPUFamily::Apple4) {
                (72, 24) // 96
            } else {
                (23, 8) // 31
            },
            max_binding_array_elements: if argument_buffers == Some(MTLArgumentBuffersTier::Tier2) {
                1_000_000
            } else if family_check && device.supportsFamily(MTLGPUFamily::Apple4) {
                96
            } else {
                31
            },
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=7
            max_sampler_binding_array_elements: if family_check
                && device.supportsFamily(MTLGPUFamily::Apple9)
            {
                500_000
            } else if family_check
                && (device.supportsFamily(MTLGPUFamily::Apple7)
                    || device.supportsFamily(MTLGPUFamily::Mac2))
            {
                // This was 1024 for Apple7, Apple8, and Mac2 in older versions of the document.
                // In new versions of the document, it is 996 for Apple7 and Apple8, with Mac2
                // values no longer listed.
                996
            } else if family_check && device.supportsFamily(MTLGPUFamily::Apple6) {
                128
            } else {
                16
            },
            // "Buffer alignment for copying an existing texture to a buffer"
            buffer_alignment: if matches!(os_type, super::OsType::Macos | super::OsType::VisionOs) {
                256
            } else if family_check && device.supportsFamily(MTLGPUFamily::Apple3) {
                16
            } else {
                64
            },
            // "Minimum constant buffer offset alignment"
            // The iOS Simulator requires 256-byte constant buffer offsets, like macOS
            // (Apple: "Developing Metal apps that run in Simulator").
            constant_buffer_offset_alignment: if cfg!(target_abi = "sim")
                || matches!(os_type, super::OsType::Macos | super::OsType::VisionOs)
            {
                256
            } else if device.supportsFeatureSet(MTLFeatureSet::macOS_GPUFamily2_v1) {
                32
            } else {
                4
            },
            max_buffer_size: if available!(macos = 10.14, ios = 12.0, tvos = 12.0, visionos = 1.0) {
                device.maxBufferLength() as u64
            } else if os_type == super::OsType::Macos {
                1 << 30 // 1GB on macOS 10.11 and up
            } else {
                1 << 28 // 256MB on iOS 8.0+
            },
            // "Maximum 1D texture width" &
            // "Maximum 2D texture width and height" &
            // "Maximum cube map texture width and height"
            max_texture_size: if family_check && device.supportsFamily(MTLGPUFamily::Apple10) {
                32768
            } else if Self::supports_any(
                device,
                &[
                    MTLFeatureSet::iOS_GPUFamily3_v1,
                    MTLFeatureSet::tvOS_GPUFamily2_v1,
                    MTLFeatureSet::macOS_GPUFamily1_v1,
                ],
            ) {
                16384
            } else {
                8192
            },
            // "Maximum 3D texture width, height, and depth"
            max_texture_3d_size: 2048,
            // "Maximum number of layers per 1D texture array, 2D texture array, or 3D texture"
            max_texture_layers: 2048,
            max_fragment_input_components: if os_type == super::OsType::Macos
                || device.supportsFeatureSet(MTLFeatureSet::iOS_GPUFamily4_v1)
            {
                124
            } else {
                60
            },
            // "Maximum number of color render targets per render pass descriptor"
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=7
            max_color_render_targets: if Self::supports_any(
                device,
                &[
                    MTLFeatureSet::iOS_GPUFamily2_v1,
                    MTLFeatureSet::tvOS_GPUFamily1_v1,
                    MTLFeatureSet::macOS_GPUFamily1_v1,
                ],
            ) {
                8
            } else {
                4
            },
            // "Maximum total render target size, per pixel, when using multiple color render targets"
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=7
            max_color_attachment_bytes_per_sample: if family_check
                && device.supportsFamily(MTLGPUFamily::Apple4)
            {
                64 // 512 bits
            } else if family_check && device.supportsFamily(MTLGPUFamily::Apple2) {
                32 // 256 bits
            } else if device.supportsFeatureSet(MTLFeatureSet::macOS_GPUFamily1_v1) {
                // No Limit, use max_color_render_targets * MAX_TARGET_PIXEL_BYTE_COST
                8 * wgt::TextureFormat::MAX_TARGET_PIXEL_BYTE_COST as u8 // 1024 bits
            } else {
                16 // 128 bits
            },
            // This limit is the minimum of:
            // - "Maximum scalar or vector inputs to a fragment function"
            // - "Maximum number of input components to a fragment function" / 4
            //
            // On non-Apple GPUs only, the Metal validation layers will error with:
            //
            // "number of shader varying components (125) exceeds limit (124).
            // Note that on macOS the following attributes count towards the
            // limit: [[position]], [[clip_distance]], [[point_size]],
            // [[point_coord]], and, when read in the fragment shader,
            // [[viewport_array_index]] & [[render_target_array_index]]."
            //
            // if the limit in the feature tables is crossed while also using
            // one of the built-ins mentioned above.
            //
            // Note that the error says "on macOS" but it actually only applies
            // to non-Apple GPUs.
            //
            // We only need to account for the position built-in since the others
            // are either not used or they already count towards the limit
            // calculation as specified by WebGPU.
            max_inter_stage_shader_variables: if family_check
                && device.supportsFamily(MTLGPUFamily::Apple4)
            {
                31 // min(124, 124 / 4)
            } else if device.supportsFeatureSet(MTLFeatureSet::macOS_GPUFamily1_v1) {
                30 // min(32, 124 / 4) - 1
            } else {
                15 // min(60, 60 / 4)
            },
            // "Maximum threads per threadgroup"
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=6
            // These are older checks but still hold true; no entry in this table supports
            // more than 1024 threads.
            // **Note:** this is used to emit the `[[max_total_threads_per_threadgroup]]`
            // attribute. This is how we guarantee that compute dispatches will always run
            // and not silently fail due to hardware register pressure or occupancy limits.
            max_threads_per_group: if Self::supports_any(
                device,
                &[
                    MTLFeatureSet::iOS_GPUFamily4_v1,
                    MTLFeatureSet::macOS_GPUFamily1_v1,
                ],
            ) {
                1024
            } else {
                512
            },
            // "Maximum total threadgroup memory allocation"
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=6
            // These are older checks but still hold true; no entry in this table supports
            // more than 32kb.
            max_total_threadgroup_memory: if Self::supports_any(
                device,
                &[
                    MTLFeatureSet::iOS_GPUFamily4_v1,
                    MTLFeatureSet::macOS_GPUFamily1_v1,
                ],
            ) {
                32 << 10
            } else {
                16 << 10
            },
            sample_count_mask,
            supports_debug_markers: Self::supports_any(
                device,
                &[
                    MTLFeatureSet::macOS_GPUFamily1_v2,
                    MTLFeatureSet::iOS_GPUFamily1_v3,
                    MTLFeatureSet::tvOS_GPUFamily1_v2,
                ],
            ),
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=4
            supports_binary_archives: family_check
                && (metal3
                    || device.supportsFamily(MTLGPUFamily::Apple3)
                    || device.supportsFamily(MTLGPUFamily::Mac2)),
            // This is just trusted blindly since docs referencing supports_any have been removed
            // but we don't want to remove feature support.
            supports_arrays_of_textures: Self::supports_any(
                device,
                &[
                    MTLFeatureSet::iOS_GPUFamily3_v2,
                    MTLFeatureSet::tvOS_GPUFamily2_v1,
                    MTLFeatureSet::macOS_GPUFamily1_v3,
                ],
            ),
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=3
            supports_arrays_of_textures_write: family_check
                && (metal3
                    || device.supportsFamily(MTLGPUFamily::Apple6)
                    || device.supportsFamily(MTLGPUFamily::Mac2)),
            // Depth clipping is supported on all macOS GPU families and iOS family 4 and later
            supports_depth_clip_control: os_type == super::OsType::Macos
                || device.supportsFeatureSet(MTLFeatureSet::iOS_GPUFamily4_v1),
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=4
            supports_shader_primitive_index: family_check
                && (metal3
                    || device.supportsFamily(MTLGPUFamily::Apple7)
                    || device.supportsFamily(MTLGPUFamily::Mac2)),
            // https://developer.apple.com/documentation/metal/mtldevice/hasunifiedmemory
            has_unified_memory: if available!(
                macos = 10.15,
                ios = 13.0,
                tvos = 13.0,
                visionos = 1.0
            ) && is_valid_objc_call(device, sel!(hasUnifiedMemory))
            {
                Some(device.hasUnifiedMemory())
            } else {
                None
            },
            timestamp_query_support,
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=4
            supports_simd_scoped_operations: family_check
                && (metal3
                    || device.supportsFamily(MTLGPUFamily::Mac2)
                    || device.supportsFamily(MTLGPUFamily::Apple7)),
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=4
            int64: family_check && (metal3 || device.supportsFamily(MTLGPUFamily::Apple3)),
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=4
            // There is also a footnote that says
            // "Some GPU devices in the Apple8 family support 64-bit atomic minimum and maximum..."
            int64_atomics_min_max: family_check
                && (device.supportsFamily(MTLGPUFamily::Apple9)
                    || (device.supportsFamily(MTLGPUFamily::Apple8)
                        && device.supportsFamily(MTLGPUFamily::Mac2))),
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=4
            float_atomics: family_check
                && (metal3
                    || device.supportsFamily(MTLGPUFamily::Apple7)
                    || device.supportsFamily(MTLGPUFamily::Mac2)),
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=5 (footnote)
            // Supported on some Metal4, Apple7, Mac2, and some other platforms can be queried with device.supportsShaderBarycentricCoordinates().
            shader_barycentrics: metal4
                || (family_check
                    && (device.supportsFamily(MTLGPUFamily::Apple7)
                        || device.supportsFamily(MTLGPUFamily::Mac2)))
                || (available!(macos = 10.15, ios = 14.0, tvos = 16.0, visionos = 1.0)
                    && is_valid_objc_call(device, sel!(supportsShaderBarycentricCoordinates))
                    && device.supportsShaderBarycentricCoordinates()),
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=3
            // See https://github.com/gfx-rs/wgpu/pull/8725 for more details
            supports_memoryless_storage: metal4
                || if family_check {
                    // Apple A7 (MTLGPUFamily::Apple1) has been tested to have support.
                    device.supportsFamily(MTLGPUFamily::Apple1)
                } else {
                    // macOS: Always rely on family check
                    // iOS/tvOS: API added in 10.0
                    // visionOS: Always rely on family check
                    available!(ios = 10.0, tvos = 10.0)
                },
            supported_vertex_amplification_factor: {
                let mut factor = 1;
                // https://developer.apple.com/documentation/metal/mtldevice/supportsvertexamplificationcount(_:)
                if available!(macos = 10.15.4, ios = 13.0, tvos = 16.0, visionos = 1.0) {
                    // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=8
                    // The table specifies either none, 2, 8, or unsupported, implying it is a relatively small power of 2
                    // The bitmask only uses 32 bits, so it can't be higher even if the device for some reason claims to support that.
                    while factor < 32 && device.supportsVertexAmplificationCount(factor * 2) {
                        factor *= 2
                    }
                }
                factor as u32
            },
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=4
            mesh_shaders,
            max_task_workgroup_count: if mesh_shaders
                && (metal4 || device.supportsFamily(MTLGPUFamily::Apple7))
            {
                u32::MAX
            } else if mesh_shaders {
                1024
            } else {
                0
            },
            max_mesh_workgroup_count: if mesh_shaders
                && device.supportsFamily(MTLGPUFamily::Apple10)
            {
                2u32.pow(22)
            } else if mesh_shaders && device.supportsFamily(MTLGPUFamily::Apple9) {
                2u32.pow(20)
            } else if mesh_shaders {
                1024
            } else {
                0
            },
            max_task_payload_size: if mesh_shaders { 16384 - 32 } else { 0 },
            supports_cooperative_matrix: family_check
                && (device.supportsFamily(MTLGPUFamily::Apple7)
                    || device.supportsFamily(MTLGPUFamily::Mac2)),
            // This `available!` condition is for residency sets, which are used by
            // wgpu's ray tracing support, and not for ray tracing itself.
            // https://developer.apple.com/documentation/metal/mtlresidencyset
            supports_raytracing: if available!(
                macos = 15.0,
                ios = 18.0,
                tvos = 18.0,
                visionos = 2.0,
            ) {
                // This is the actual ray tracing feature detection. Runtime detection with
                // `supportsRayTracing{,FromRender}` picks up a few devices before Apple6,
                // but requires the capture device workaround.
                (family_check && device.supportsFamily(MTLGPUFamily::Apple6))
                    || (is_valid_objc_call(device, sel!(supportsRaytracing))
                        && device.supportsRaytracing()
                        && is_valid_objc_call(device, sel!(supportsRaytracingFromRender))
                        && device.supportsRaytracingFromRender())
            } else {
                false
            },
            shader_per_vertex: family_check && device.supportsFamily(MTLGPUFamily::Apple10),

            //https://developer.apple.com/documentation/metal/mtltexturetype/type2dmultisamplearray
            supports_multisample_array: available!(
                macos = 10.14,
                ios = 14.0,
                tvos = 16.0,
                visionos = 1.0
            ),
            supports_debug_printf: msl_version >= MTLLanguageVersion::Version3_2,
            texture_component_swizzle: family_check
                && (metal3
                    || device.supportsFamily(MTLGPUFamily::Mac2)
                    || device.supportsFamily(MTLGPUFamily::Apple2)),
        })
    }

    pub fn features(&self, capabilities: &crate::Capabilities) -> wgt::Features {
        use wgt::Features as F;

        let mut features = F::empty()
            | F::ADDRESS_MODE_CLAMP_TO_ZERO
            | F::BGRA8UNORM_STORAGE
            | F::CLEAR_TEXTURE
            | F::CLIP_DISTANCES
            | F::COMPUTE_PIPELINE_SUBGROUP_SIZE
            | F::DEPTH32FLOAT_STENCIL8
            | F::EXTERNAL_TEXTURE
            | F::FLOAT32_BLENDABLE
            | F::IMMEDIATES
            | F::MAPPABLE_PRIMARY_BUFFERS
            | F::PASSTHROUGH_SHADERS
            | F::POLYGON_MODE_LINE
            | F::SHADER_F16
            | F::SHADER_I16
            | F::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
            | F::TEXTURE_FORMAT_16BIT_NORM
            | F::TEXTURE_FORMAT_NV12
            | F::TEXTURE_FORMAT_P010
            | F::UNRESTRICTED_BYTES_PER_ROW
            | F::VERTEX_WRITABLE_STORAGE;

        features.set(F::TEXTURE_COMPONENT_SWIZZLE, self.texture_component_swizzle);
        features.set(F::FLOAT32_FILTERABLE, self.supports_float_filtering);
        features.set(
            F::INDIRECT_FIRST_INSTANCE,
            self.indirect_draw_dispatch && self.msl_version >= MTLLanguageVersion::Version1_2,
        );
        features.set(
            F::TIMESTAMP_QUERY,
            self.timestamp_query_support
                .contains(TimestampQuerySupport::STAGE_BOUNDARIES),
        );
        features.set(
            F::TIMESTAMP_QUERY_INSIDE_ENCODERS,
            self.timestamp_query_support
                .contains(TimestampQuerySupport::ON_BLIT_ENCODER),
        );
        features.set(
            F::TIMESTAMP_QUERY_INSIDE_PASSES,
            self.timestamp_query_support
                .contains(TimestampQuerySupport::INSIDE_WGPU_PASSES),
        );
        features.set(
            F::DUAL_SOURCE_BLENDING,
            self.msl_version >= MTLLanguageVersion::Version1_2 && self.dual_source_blending,
        );
        features.set(
            F::SHADER_EARLY_DEPTH_TEST,
            MTLLanguageVersion::Version1_2 <= self.msl_version,
        );
        features.set(F::TEXTURE_COMPRESSION_ASTC, self.format_astc);
        features.set(F::TEXTURE_COMPRESSION_ASTC_HDR, self.format_astc_hdr);
        features.set(F::TEXTURE_COMPRESSION_ASTC_SLICED_3D, self.format_astc_3d);
        features.set(F::TEXTURE_COMPRESSION_BC, self.format_bc);
        features.set(F::TEXTURE_COMPRESSION_BC_SLICED_3D, self.format_bc); // BC guarantees Sliced 3D
        features.set(F::TEXTURE_COMPRESSION_ETC2, self.format_eac_etc);

        features.set(F::DEPTH_CLIP_CONTROL, self.supports_depth_clip_control);
        features.set(
            F::PRIMITIVE_INDEX,
            self.supports_shader_primitive_index
                && self.msl_version >= MTLLanguageVersion::Version2_3,
        );

        features.set(
            F::TEXTURE_BINDING_ARRAY
                | F::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
                | F::STORAGE_TEXTURE_ARRAY_NON_UNIFORM_INDEXING
                | F::PARTIALLY_BOUND_BINDING_ARRAY,
            self.msl_version >= MTLLanguageVersion::Version3_0
                && self.supports_arrays_of_textures
                && self
                    .argument_buffers
                    .unwrap_or(MTLArgumentBuffersTier::Tier1)
                    >= MTLArgumentBuffersTier::Tier2,
        );
        features.set(
            F::BUFFER_BINDING_ARRAY,
            self.msl_version >= MTLLanguageVersion::Version2_0
                && self
                    .argument_buffers
                    .unwrap_or(MTLArgumentBuffersTier::Tier1)
                    >= MTLArgumentBuffersTier::Tier2,
        );
        features.set(
            F::STORAGE_RESOURCE_BINDING_ARRAY,
            self.msl_version >= MTLLanguageVersion::Version3_0
                && self.supports_arrays_of_textures
                && self.supports_arrays_of_textures_write
                && self
                    .argument_buffers
                    .unwrap_or(MTLArgumentBuffersTier::Tier1)
                    >= MTLArgumentBuffersTier::Tier2,
        );
        features.set(
            F::SHADER_INT64,
            self.int64 && self.msl_version >= MTLLanguageVersion::Version2_3,
        );
        features.set(
            F::SHADER_INT64_ATOMIC_MIN_MAX,
            self.int64_atomics_min_max && self.msl_version >= MTLLanguageVersion::Version2_4,
        );
        features.set(
            F::TEXTURE_INT64_ATOMIC,
            self.int64_atomics_min_max && self.msl_version >= MTLLanguageVersion::Version3_1,
        );
        features.set(
            F::TEXTURE_ATOMIC,
            self.msl_version >= MTLLanguageVersion::Version3_1,
        );
        features.set(
            F::SHADER_FLOAT32_ATOMIC,
            self.float_atomics && self.msl_version >= MTLLanguageVersion::Version3_0,
        );
        features.set(
            F::MEMORY_DECORATION_COHERENT,
            self.msl_version >= MTLLanguageVersion::Version3_2,
        );

        features.set(
            F::ADDRESS_MODE_CLAMP_TO_BORDER,
            self.sampler_clamp_to_border,
        );

        features.set(F::RG11B10UFLOAT_RENDERABLE, self.format_rg11b10_all);

        features.set(
            F::SHADER_BARYCENTRICS,
            self.shader_barycentrics && self.msl_version >= MTLLanguageVersion::Version2_3,
        );

        features.set(
            F::SHADER_PER_VERTEX,
            self.shader_per_vertex && self.msl_version >= MTLLanguageVersion::Version4_0,
        );

        if self.supports_simd_scoped_operations
            && self.msl_version >= MTLLanguageVersion::Version2_0
        {
            features.insert(F::SUBGROUP | F::SUBGROUP_BARRIER);
        }

        features.set(
            F::EXPERIMENTAL_MESH_SHADER | F::EXPERIMENTAL_MESH_SHADER_POINTS,
            self.mesh_shaders,
        );
        features.set(
            F::EXPERIMENTAL_MESH_SHADER_MULTIVIEW,
            self.supported_vertex_amplification_factor > 1 && self.mesh_shaders,
        );

        // Cooperative matrix (simdgroup matrix) requires MSL 2.3+
        features.set(
            F::EXPERIMENTAL_COOPERATIVE_MATRIX,
            self.supports_cooperative_matrix && self.msl_version >= MTLLanguageVersion::Version2_3,
        );

        if self.supported_vertex_amplification_factor > 1
            && self.msl_version >= MTLLanguageVersion::Version2_2
        {
            features.insert(F::MULTIVIEW);
        }

        features.set(
            F::EXPERIMENTAL_RAY_QUERY,
            self.supports_raytracing && self.msl_version >= MTLLanguageVersion::Version2_4,
        );

        features.set(F::MULTISAMPLE_ARRAY, self.supports_multisample_array);
        features.set(F::DEBUG_PRINTF, self.supports_debug_printf);

        features.set(
            F::CORE_FEATURES_AND_LIMITS,
            crate::auxil::supports_core_features_and_limits(
                &capabilities.limits,
                &capabilities.downlevel,
            ),
        );

        features
    }

    pub fn capabilities(&self, instance_flags: wgt::InstanceFlags) -> crate::Capabilities {
        let mut downlevel = wgt::DownlevelCapabilities::default();
        downlevel.flags.set(
            wgt::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE,
            self.fragment_rw_storage,
        );
        downlevel.flags.set(
            wgt::DownlevelFlags::CUBE_ARRAY_TEXTURES,
            self.texture_cube_array,
        );
        // TODO: separate the mutable comparisons from immutable ones
        downlevel.flags.set(
            wgt::DownlevelFlags::COMPARISON_SAMPLERS,
            self.mutable_comparison_samplers,
        );
        downlevel.flags.set(
            wgt::DownlevelFlags::INDIRECT_EXECUTION,
            self.indirect_draw_dispatch,
        );
        // TODO: add another flag for `first_instance`
        downlevel.flags.set(
            wgt::DownlevelFlags::BASE_VERTEX,
            self.base_vertex_first_instance_drawing,
        );
        downlevel.flags.set(
            wgt::DownlevelFlags::MSL2_1,
            self.msl_version >= MTLLanguageVersion::Version2_1,
        );
        downlevel.flags.set(
            wgt::DownlevelFlags::TEXTURE_COMPRESSION,
            self.format_bc || (self.format_eac_etc && self.format_astc),
        );

        let max_storage_buffers_per_shader_stage;
        let max_uniform_buffers_per_shader_stage;
        let max_vertex_buffers;
        let max_acceleration_structures_per_shader_stage;
        let max_buffers_and_acceleration_structures_per_shader_stage;

        // Metal has a single buffer limit that we must split across 3 WebGPU limits:
        //  - maxStorageBuffersPerShaderStage; must be at least 8
        //  - maxUniformBuffersPerShaderStage; must be at least 12
        //  - maxVertexBuffers; must be at least 8
        // We also have to reserve 2 additional internal buffers:
        //  - one for immediate data
        //  - one for sizes of other buffers
        if instance_flags.contains(wgt::InstanceFlags::STRICT_WEBGPU_COMPLIANCE) {
            max_storage_buffers_per_shader_stage = 9;
            max_uniform_buffers_per_shader_stage = 12;
            max_vertex_buffers = 8;
            max_acceleration_structures_per_shader_stage = 0;
            max_buffers_and_acceleration_structures_per_shader_stage = u32::MAX;
        } else {
            const MAX_USABLE_BUFFERS: u32 = MAX_BUFFERS - 2;
            max_storage_buffers_per_shader_stage = MAX_USABLE_BUFFERS;
            max_uniform_buffers_per_shader_stage = MAX_USABLE_BUFFERS;
            max_vertex_buffers = MAX_USABLE_BUFFERS;
            max_acceleration_structures_per_shader_stage = MAX_USABLE_BUFFERS;
            max_buffers_and_acceleration_structures_per_shader_stage = MAX_USABLE_BUFFERS;
        }

        let (max_sampled_textures_per_shader_stage, max_storage_textures_per_shader_stage) =
            self.max_textures_per_stage;
        let limits = crate::auxil::adjust_raw_limits(wgt::Limits {
            //
            // WebGPU LIMITS:
            // Based on https://gpuweb.github.io/gpuweb/correspondence/#limits
            //
            max_texture_dimension_1d: self.max_texture_size as u32,
            max_texture_dimension_2d: self.max_texture_size as u32,
            max_texture_dimension_3d: self.max_texture_3d_size as u32,
            max_texture_array_layers: self.max_texture_layers as u32,
            // No limit.
            max_bind_groups: u32::MAX,
            // No limit. Once we start using argument buffers we should set this appropriately.
            max_bind_groups_plus_vertex_buffers: u32::MAX,
            // No limit.
            max_bindings_per_bind_group: u32::MAX,
            // No limit, use maxUniformBuffersPerShaderStage.
            max_dynamic_uniform_buffers_per_pipeline_layout: max_uniform_buffers_per_shader_stage,
            // No limit, use maxStorageBuffersPerShaderStage.
            max_dynamic_storage_buffers_per_pipeline_layout: max_storage_buffers_per_shader_stage,
            // "Maximum number of entries in the sampler state argument table, per graphics or kernel function"
            max_samplers_per_shader_stage: 16,
            max_sampled_textures_per_shader_stage,
            max_storage_buffers_per_shader_stage,
            max_storage_buffers_in_vertex_stage: 0,
            max_storage_buffers_in_fragment_stage: 0,
            max_storage_textures_per_shader_stage,
            max_storage_textures_in_vertex_stage: 0,
            max_storage_textures_in_fragment_stage: 0,
            max_uniform_buffers_per_shader_stage,
            max_vertex_buffers,
            max_buffer_size: self.max_buffer_size,
            // No limit, use maxBufferSize.
            max_uniform_buffer_binding_size: self.max_buffer_size,
            // naga bounds-checks use `uint`. Limit to `u32::MAX` if enabled.
            max_storage_buffer_binding_size: self
                .max_buffer_size
                .min(u64::from(u32::MAX) & !(wgt::STORAGE_BINDING_SIZE_ALIGNMENT as u64 - 1)),
            min_uniform_buffer_offset_alignment: self.constant_buffer_offset_alignment,
            // No documented limit. Use 32, which is the lowest allowed value.
            min_storage_buffer_offset_alignment: 32,
            // "Maximum number of vertex attributes, per vertex descriptor"
            max_vertex_attributes: 31,
            // No documented limit, matches Vulkan's minimum limit and D3D12's static limit.
            max_vertex_buffer_array_stride: 2048,
            max_inter_stage_shader_variables: self.max_inter_stage_shader_variables,
            max_color_attachments: self.max_color_render_targets as u32,
            max_color_attachment_bytes_per_sample: self.max_color_attachment_bytes_per_sample
                as u32,
            max_compute_workgroup_storage_size: self.max_total_threadgroup_memory,
            max_compute_invocations_per_workgroup: self.max_threads_per_group,
            max_compute_workgroup_size_x: self.max_threads_per_group,
            max_compute_workgroup_size_y: self.max_threads_per_group,
            max_compute_workgroup_size_z: self.max_threads_per_group,
            // No documented limit, matches Vulkan's minimum limit and D3D12's static limit.
            max_compute_workgroups_per_dimension: 0xFFFF,
            max_immediate_size: 0x1000,
            //
            // NATIVE (Non-WebGPU) LIMITS:
            //
            max_non_sampler_bindings: u32::MAX,

            max_binding_array_elements_per_shader_stage: self.max_binding_array_elements,
            max_binding_array_sampler_elements_per_shader_stage: self
                .max_sampler_binding_array_elements,
            max_binding_array_acceleration_structure_elements_per_shader_stage: 0,

            // from https://developer.apple.com/documentation/metal/mtlaccelerationstructureusage/extendedlimits
            max_blas_primitive_count: 1 << 28,
            max_blas_geometry_count: 1 << 24,
            max_tlas_instance_count: 1 << 24,
            // From 2.17.7 in https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
            // > [Acceleration structures] are opaque objects that can be bound directly using
            // buffer binding points or via argument buffers
            max_acceleration_structures_per_shader_stage,
            max_buffers_and_acceleration_structures_per_shader_stage,

            max_multiview_view_count: if self.supported_vertex_amplification_factor > 1 {
                self.supported_vertex_amplification_factor
            } else {
                0
            },

            // Should be not too large
            max_task_workgroup_total_count: self.max_task_workgroup_count,
            max_task_workgroups_per_dimension: self.max_task_workgroup_count,
            max_mesh_workgroup_total_count: self.max_mesh_workgroup_count,
            max_mesh_workgroups_per_dimension: self.max_mesh_workgroup_count,
            max_task_invocations_per_workgroup: if self.mesh_shaders { 1024 } else { 0 },
            max_task_invocations_per_dimension: if self.mesh_shaders { 1024 } else { 0 },
            max_mesh_invocations_per_workgroup: if self.mesh_shaders { 1024 } else { 0 },
            max_mesh_invocations_per_dimension: if self.mesh_shaders { 1024 } else { 0 },
            // Using certain variables or debuggers can reduce the size by 32 bytes
            max_task_payload_size: self.max_task_payload_size,
            max_mesh_output_vertices: 256,
            max_mesh_output_primitives: 256,
            max_mesh_output_layers: self.max_texture_layers as u32,
            max_mesh_multiview_view_count: 0,
            // unimplemented
            max_ray_dispatch_count: 0,
            max_ray_recursion_depth: 0,
        });

        crate::Capabilities {
            limits,
            alignments: crate::Alignments {
                buffer_copy_offset: wgt::BufferSize::new(self.buffer_alignment).unwrap(),
                buffer_copy_pitch: wgt::BufferSize::new(4).unwrap(),
                // This backend has Naga incorporate bounds checks into the
                // Metal Shading Language it generates, so from `wgpu_hal`'s
                // users' point of view, references are tightly checked.
                uniform_bounds_check_alignment: wgt::BufferSize::new(1).unwrap(),
                raw_tlas_instance_size: u32::try_from(size_of::<
                    MTLIndirectAccelerationStructureInstanceDescriptor,
                >())
                .unwrap(),
                ray_tracing_scratch_buffer_alignment: 1,
                // Not yet supported
                ray_tracing_pipeline_group_data_size: 0,
                ray_tracing_pipeline_group_data_alignment: 0,
                ray_tracing_pipeline_data_offset_alignment: 0,
            },
            downlevel,
            cooperative_matrix_properties: self.cooperative_matrix_properties(),
            ray_tracing_invocation_reorder_mode: wgt::RayTracingInvocationReorderMode::None,
        }
    }

    /// Returns the supported cooperative matrix configurations for Metal.
    ///
    /// Metal's simdgroup_matrix supports 8x8 tiles with f16 and f32 element types.
    fn cooperative_matrix_properties(&self) -> Vec<wgt::CooperativeMatrixProperties> {
        if !self.supports_cooperative_matrix || self.msl_version < MTLLanguageVersion::Version2_3 {
            return Vec::new();
        }

        vec![
            // 8x8 f32 configuration
            wgt::CooperativeMatrixProperties {
                m_size: 8,
                n_size: 8,
                k_size: 8,
                ab_type: wgt::CooperativeScalarType::F32,
                cr_type: wgt::CooperativeScalarType::F32,
                saturating_accumulation: false,
            },
            // 8x8 f16 configuration
            wgt::CooperativeMatrixProperties {
                m_size: 8,
                n_size: 8,
                k_size: 8,
                ab_type: wgt::CooperativeScalarType::F16,
                cr_type: wgt::CooperativeScalarType::F16,
                saturating_accumulation: false,
            },
            // Mixed precision: f16 inputs, f32 accumulator
            wgt::CooperativeMatrixProperties {
                m_size: 8,
                n_size: 8,
                k_size: 8,
                ab_type: wgt::CooperativeScalarType::F16,
                cr_type: wgt::CooperativeScalarType::F32,
                saturating_accumulation: false,
            },
        ]
    }

    pub fn private_capabilities(&self) -> super::PrivateCapabilities {
        super::PrivateCapabilities {
            msl_version: self.msl_version,
            low_power: self.low_power,
            headless: self.headless,
            has_unified_memory: self.has_unified_memory,
            timestamp_query_support: self.timestamp_query_support,
            supports_memoryless_storage: self.supports_memoryless_storage,
            mesh_shaders: self.mesh_shaders,
            indirect_command_buffers_rendering: self.indirect_command_buffers_rendering,
            indirect_command_buffers_mesh: self.indirect_command_buffers_mesh,
            indirect_command_buffers_optimize: self.indirect_command_buffers_optimize,
            supports_debug_printf: self.supports_debug_printf,
            texture_component_swizzle: self.texture_component_swizzle,
        }
    }

    pub fn private_texture_format_capabilities(&self) -> super::PrivateTextureFormatCapabilities {
        super::PrivateTextureFormatCapabilities {
            read_write_texture_tier: self.read_write_texture_tier,
            sample_count_mask: self.sample_count_mask,
            int64_atomics_min_max: self.int64_atomics_min_max,
            msaa_desktop: self.msaa_desktop,
            msaa_apple3: self.msaa_apple3,
            msaa_apple7: self.msaa_apple7,
            format_r32float_all: self.format_r32float_all,
            format_rgba8_srgb_all: self.format_rgba8_srgb_all,
            format_rgb10a2_uint_write: self.format_rgb10a2_uint_write,
            format_rgb10a2_unorm_all: self.format_rgb10a2_unorm_all,
            format_rg11b10_all: self.format_rg11b10_all,
            format_rg32float_all: self.format_rg32float_all,
            format_rgba32float_all: self.format_rgba32float_all,
            format_depth16unorm: self.format_depth16unorm,
            format_depth16unorm_filter: self.format_depth16unorm_filter,
            format_depth32float_filter: self.format_depth32float_filter,
            format_depth24_stencil8: self.format_depth24_stencil8,
            format_bc: self.format_bc,
            format_eac_etc: self.format_eac_etc,
            format_astc: self.format_astc,
            format_astc_hdr: self.format_astc_hdr,
        }
    }
}

impl super::PrivateCapabilities {
    pub fn device_type(&self) -> wgt::DeviceType {
        if self.has_unified_memory.unwrap_or(self.low_power) {
            wgt::DeviceType::IntegratedGpu
        } else {
            wgt::DeviceType::DiscreteGpu
        }
    }
}

impl super::PrivateTextureFormatCapabilities {
    pub fn map_format(&self, format: wgt::TextureFormat) -> MTLPixelFormat {
        use wgt::TextureFormat as Tf;
        use MTLPixelFormat as MTL;
        match format {
            Tf::R8Unorm => MTL::R8Unorm,
            Tf::R8Snorm => MTL::R8Snorm,
            Tf::R8Uint => MTL::R8Uint,
            Tf::R8Sint => MTL::R8Sint,
            Tf::R16Uint => MTL::R16Uint,
            Tf::R16Sint => MTL::R16Sint,
            Tf::R16Unorm => MTL::R16Unorm,
            Tf::R16Snorm => MTL::R16Snorm,
            Tf::R16Float => MTL::R16Float,
            Tf::Rg8Unorm => MTL::RG8Unorm,
            Tf::Rg8Snorm => MTL::RG8Snorm,
            Tf::Rg8Uint => MTL::RG8Uint,
            Tf::Rg8Sint => MTL::RG8Sint,
            Tf::Rg16Unorm => MTL::RG16Unorm,
            Tf::Rg16Snorm => MTL::RG16Snorm,
            Tf::R32Uint => MTL::R32Uint,
            Tf::R32Sint => MTL::R32Sint,
            Tf::R32Float => MTL::R32Float,
            Tf::Rg16Uint => MTL::RG16Uint,
            Tf::Rg16Sint => MTL::RG16Sint,
            Tf::Rg16Float => MTL::RG16Float,
            Tf::Rgba8Unorm => MTL::RGBA8Unorm,
            Tf::Rgba8UnormSrgb => MTL::RGBA8Unorm_sRGB,
            Tf::Bgra8UnormSrgb => MTL::BGRA8Unorm_sRGB,
            Tf::Rgba8Snorm => MTL::RGBA8Snorm,
            Tf::Bgra8Unorm => MTL::BGRA8Unorm,
            Tf::Rgba8Uint => MTL::RGBA8Uint,
            Tf::Rgba8Sint => MTL::RGBA8Sint,
            Tf::Rgb10a2Uint => MTL::RGB10A2Uint,
            Tf::Rgb10a2Unorm => MTL::RGB10A2Unorm,
            Tf::Rg11b10Ufloat => MTL::RG11B10Float,
            // Ruint64 textures are emulated on metal
            Tf::R64Uint => MTL::RG32Uint,
            Tf::Rg32Uint => MTL::RG32Uint,
            Tf::Rg32Sint => MTL::RG32Sint,
            Tf::Rg32Float => MTL::RG32Float,
            Tf::Rgba16Uint => MTL::RGBA16Uint,
            Tf::Rgba16Sint => MTL::RGBA16Sint,
            Tf::Rgba16Unorm => MTL::RGBA16Unorm,
            Tf::Rgba16Snorm => MTL::RGBA16Snorm,
            Tf::Rgba16Float => MTL::RGBA16Float,
            Tf::Rgba32Uint => MTL::RGBA32Uint,
            Tf::Rgba32Sint => MTL::RGBA32Sint,
            Tf::Rgba32Float => MTL::RGBA32Float,
            Tf::Stencil8 => MTL::Stencil8,
            Tf::Depth16Unorm => MTL::Depth16Unorm,
            Tf::Depth32Float => MTL::Depth32Float,
            Tf::Depth32FloatStencil8 => MTL::Depth32Float_Stencil8,
            Tf::Depth24Plus => {
                if self.format_depth24_stencil8 {
                    MTL::Depth24Unorm_Stencil8
                } else {
                    MTL::Depth32Float
                }
            }
            Tf::Depth24PlusStencil8 => {
                if self.format_depth24_stencil8 {
                    MTL::Depth24Unorm_Stencil8
                } else {
                    MTL::Depth32Float_Stencil8
                }
            }
            Tf::NV12 => unreachable!(),
            Tf::P010 => unreachable!(),
            Tf::Rgb9e5Ufloat => MTL::RGB9E5Float,
            Tf::Bc1RgbaUnorm => MTL::BC1_RGBA,
            Tf::Bc1RgbaUnormSrgb => MTL::BC1_RGBA_sRGB,
            Tf::Bc2RgbaUnorm => MTL::BC2_RGBA,
            Tf::Bc2RgbaUnormSrgb => MTL::BC2_RGBA_sRGB,
            Tf::Bc3RgbaUnorm => MTL::BC3_RGBA,
            Tf::Bc3RgbaUnormSrgb => MTL::BC3_RGBA_sRGB,
            Tf::Bc4RUnorm => MTL::BC4_RUnorm,
            Tf::Bc4RSnorm => MTL::BC4_RSnorm,
            Tf::Bc5RgUnorm => MTL::BC5_RGUnorm,
            Tf::Bc5RgSnorm => MTL::BC5_RGSnorm,
            Tf::Bc6hRgbFloat => MTL::BC6H_RGBFloat,
            Tf::Bc6hRgbUfloat => MTL::BC6H_RGBUfloat,
            Tf::Bc7RgbaUnorm => MTL::BC7_RGBAUnorm,
            Tf::Bc7RgbaUnormSrgb => MTL::BC7_RGBAUnorm_sRGB,
            Tf::Etc2Rgb8Unorm => MTL::ETC2_RGB8,
            Tf::Etc2Rgb8UnormSrgb => MTL::ETC2_RGB8_sRGB,
            Tf::Etc2Rgb8A1Unorm => MTL::ETC2_RGB8A1,
            Tf::Etc2Rgb8A1UnormSrgb => MTL::ETC2_RGB8A1_sRGB,
            Tf::Etc2Rgba8Unorm => MTL::EAC_RGBA8,
            Tf::Etc2Rgba8UnormSrgb => MTL::EAC_RGBA8_sRGB,
            Tf::EacR11Unorm => MTL::EAC_R11Unorm,
            Tf::EacR11Snorm => MTL::EAC_R11Snorm,
            Tf::EacRg11Unorm => MTL::EAC_RG11Unorm,
            Tf::EacRg11Snorm => MTL::EAC_RG11Snorm,
            Tf::Astc { block, channel } => match channel {
                AstcChannel::Unorm => match block {
                    AstcBlock::B4x4 => MTL::ASTC_4x4_LDR,
                    AstcBlock::B5x4 => MTL::ASTC_5x4_LDR,
                    AstcBlock::B5x5 => MTL::ASTC_5x5_LDR,
                    AstcBlock::B6x5 => MTL::ASTC_6x5_LDR,
                    AstcBlock::B6x6 => MTL::ASTC_6x6_LDR,
                    AstcBlock::B8x5 => MTL::ASTC_8x5_LDR,
                    AstcBlock::B8x6 => MTL::ASTC_8x6_LDR,
                    AstcBlock::B8x8 => MTL::ASTC_8x8_LDR,
                    AstcBlock::B10x5 => MTL::ASTC_10x5_LDR,
                    AstcBlock::B10x6 => MTL::ASTC_10x6_LDR,
                    AstcBlock::B10x8 => MTL::ASTC_10x8_LDR,
                    AstcBlock::B10x10 => MTL::ASTC_10x10_LDR,
                    AstcBlock::B12x10 => MTL::ASTC_12x10_LDR,
                    AstcBlock::B12x12 => MTL::ASTC_12x12_LDR,
                },
                AstcChannel::UnormSrgb => match block {
                    AstcBlock::B4x4 => MTL::ASTC_4x4_sRGB,
                    AstcBlock::B5x4 => MTL::ASTC_5x4_sRGB,
                    AstcBlock::B5x5 => MTL::ASTC_5x5_sRGB,
                    AstcBlock::B6x5 => MTL::ASTC_6x5_sRGB,
                    AstcBlock::B6x6 => MTL::ASTC_6x6_sRGB,
                    AstcBlock::B8x5 => MTL::ASTC_8x5_sRGB,
                    AstcBlock::B8x6 => MTL::ASTC_8x6_sRGB,
                    AstcBlock::B8x8 => MTL::ASTC_8x8_sRGB,
                    AstcBlock::B10x5 => MTL::ASTC_10x5_sRGB,
                    AstcBlock::B10x6 => MTL::ASTC_10x6_sRGB,
                    AstcBlock::B10x8 => MTL::ASTC_10x8_sRGB,
                    AstcBlock::B10x10 => MTL::ASTC_10x10_sRGB,
                    AstcBlock::B12x10 => MTL::ASTC_12x10_sRGB,
                    AstcBlock::B12x12 => MTL::ASTC_12x12_sRGB,
                },
                AstcChannel::Hdr => match block {
                    AstcBlock::B4x4 => MTL::ASTC_4x4_HDR,
                    AstcBlock::B5x4 => MTL::ASTC_5x4_HDR,
                    AstcBlock::B5x5 => MTL::ASTC_5x5_HDR,
                    AstcBlock::B6x5 => MTL::ASTC_6x5_HDR,
                    AstcBlock::B6x6 => MTL::ASTC_6x6_HDR,
                    AstcBlock::B8x5 => MTL::ASTC_8x5_HDR,
                    AstcBlock::B8x6 => MTL::ASTC_8x6_HDR,
                    AstcBlock::B8x8 => MTL::ASTC_8x8_HDR,
                    AstcBlock::B10x5 => MTL::ASTC_10x5_HDR,
                    AstcBlock::B10x6 => MTL::ASTC_10x6_HDR,
                    AstcBlock::B10x8 => MTL::ASTC_10x8_HDR,
                    AstcBlock::B10x10 => MTL::ASTC_10x10_HDR,
                    AstcBlock::B12x10 => MTL::ASTC_12x10_HDR,
                    AstcBlock::B12x12 => MTL::ASTC_12x12_HDR,
                },
            },
        }
    }

    pub fn map_view_format(
        &self,
        format: wgt::TextureFormat,
        aspects: crate::FormatAspects,
    ) -> MTLPixelFormat {
        use crate::FormatAspects as Fa;
        use wgt::TextureFormat as Tf;
        use MTLPixelFormat as MTL;
        match (format, aspects) {
            // map combined depth-stencil format to their stencil-only format
            // see https://developer.apple.com/library/archive/documentation/Miscellaneous/Conceptual/MetalProgrammingGuide/WhatsNewiniOS10tvOS10andOSX1012/WhatsNewiniOS10tvOS10andOSX1012.html#//apple_ref/doc/uid/TP40014221-CH14-DontLinkElementID_77
            (Tf::Depth24PlusStencil8, Fa::STENCIL) => {
                if self.format_depth24_stencil8 {
                    MTL::X24_Stencil8
                } else {
                    MTL::X32_Stencil8
                }
            }
            (Tf::Depth32FloatStencil8, Fa::STENCIL) => MTL::X32_Stencil8,

            _ => self.map_format(format),
        }
    }
}

impl super::PrivateDisabilities {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Self {
        let is_intel = device.name().to_string().starts_with("Intel");
        Self {
            broken_viewport_near_depth: is_intel
                && !device.supportsFeatureSet(MTLFeatureSet::macOS_GPUFamily1_v4),
            broken_layered_clear_image: is_intel,
        }
    }
}

impl super::OsType {
    fn new(version: NSOperatingSystemVersion, device: &ProtocolObject<dyn MTLDevice>) -> Self {
        // Metal was first introduced in OS X 10.11 and iOS 8. The current version number of visionOS is 1.0.0. Additionally,
        // on the Simulator, Apple only provides the Apple2 GPU capability, and the Apple2+ GPU capability covers the capabilities of Apple2.
        // Therefore, the following conditions can be used to determine if it is visionOS.
        // https://developer.apple.com/documentation/metal/developing_metal_apps_that_run_in_simulator
        let os_is_vision = version.majorVersion < 8 && device.supportsFamily(MTLGPUFamily::Apple2);
        let os_is_mac = device.supportsFeatureSet(MTLFeatureSet::macOS_GPUFamily1_v1);
        let os_is_tvos = device.supportsFeatureSet(MTLFeatureSet::tvOS_GPUFamily1_v1);
        if os_is_vision {
            Self::VisionOs
        } else if os_is_mac {
            Self::Macos
        } else if os_is_tvos {
            Self::Tvos
        } else {
            Self::Ios
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::OsType;
    use super::{render_icb_probe_allowed, MTLArgumentBuffersTier};

    #[test]
    fn render_icb_probe_skipped_on_tier1_macs() {
        let tier1 = Some(MTLArgumentBuffersTier::Tier1);
        let tier2 = Some(MTLArgumentBuffersTier::Tier2);
        assert!(!render_icb_probe_allowed(false, OsType::Macos, tier1));
        assert!(render_icb_probe_allowed(false, OsType::Macos, tier2));
        assert!(render_icb_probe_allowed(false, OsType::Ios, tier1));
        assert!(render_icb_probe_allowed(false, OsType::Ios, tier2));
        assert!(!render_icb_probe_allowed(true, OsType::Macos, tier2));
        assert!(!render_icb_probe_allowed(true, OsType::Ios, tier2));
    }

    #[test]
    fn concurrent_compilation_burst_and_explicit_modes() {
        use crate::{Adapter as _, Instance as _};
        #[cfg(target_os = "macos")]
        use objc2_metal::MTLDevice as _;

        let make_instance = |mode| unsafe {
            super::super::Instance::init(&crate::InstanceDescriptor {
                name: "test",
                flags: wgt::InstanceFlags::empty(),
                memory_budget_thresholds: wgt::MemoryBudgetThresholds::default(),
                backend_options: wgt::BackendOptions {
                    metal: wgt::MetalBackendOptions {
                        concurrent_compilation: mode,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                telemetry: None,
                display: None,
            })
            .unwrap()
        };

        let disabled_instance = make_instance(wgt::MetalConcurrentCompilation::Disabled);
        let adapters = unsafe { disabled_instance.enumerate_adapters(None, None) };
        if adapters.is_empty() {
            return;
        }
        let raw_dev = adapters[0].adapter.raw_device();
        #[cfg(target_os = "macos")]
        if objc2::available!(macos = 13.3)
            && super::is_valid_objc_call(
                raw_dev,
                objc2::sel!(setShouldMaximizeConcurrentCompilation:),
            )
        {
            raw_dev.setShouldMaximizeConcurrentCompilation(false);
        }

        // OnBurst stays false for < 4 concurrent compilations and latches true at 4.
        let burst_instance = make_instance(wgt::MetalConcurrentCompilation::OnBurst);
        let burst_adapters = unsafe { burst_instance.enumerate_adapters(None, None) };
        let shared = &burst_adapters[0].adapter.shared;
        {
            let _g1 = shared.begin_compilation();
            let _g2 = shared.begin_compilation();
            let _g3 = shared.begin_compilation();
            #[cfg(target_os = "macos")]
            assert!(!shared
                .concurrent_compilation_latched
                .load(core::sync::atomic::Ordering::Acquire));
            let _g4 = shared.begin_compilation();
            #[cfg(target_os = "macos")]
            if objc2::available!(macos = 13.3) {
                assert!(shared
                    .concurrent_compilation_latched
                    .load(core::sync::atomic::Ordering::Acquire));
                assert!(shared.device.shouldMaximizeConcurrentCompilation());
            }
        }

        // Reset before testing Enabled.
        #[cfg(target_os = "macos")]
        if objc2::available!(macos = 13.3)
            && super::is_valid_objc_call(
                raw_dev,
                objc2::sel!(setShouldMaximizeConcurrentCompilation:),
            )
        {
            raw_dev.setShouldMaximizeConcurrentCompilation(false);
        }

        let enabled_instance = make_instance(wgt::MetalConcurrentCompilation::Enabled);
        let enabled_adapters = unsafe { enabled_instance.enumerate_adapters(None, None) };
        let _open = unsafe {
            enabled_adapters[0].adapter.open(
                enabled_adapters[0].features,
                &enabled_adapters[0].capabilities.limits,
                &wgt::MemoryHints::Performance,
                0,
            )
        }
        .unwrap();
        #[cfg(target_os = "macos")]
        if objc2::available!(macos = 13.3) {
            assert!(enabled_adapters[0]
                .adapter
                .raw_device()
                .shouldMaximizeConcurrentCompilation());
            raw_dev.setShouldMaximizeConcurrentCompilation(false);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = raw_dev;
    }
}

#[cfg(test)]
mod msl_tests {
    use super::{select_msl_version, MTLLanguageVersion as Msl, MSL_VERSIONS};
    use alloc::vec::Vec;
    use wgt::{MetalBackendOptions, MetalShadingLanguageVersion as Version};

    #[test]
    fn default_uses_os_version_without_probing() {
        assert_eq!(
            select_msl_version(
                Msl::Version3_2,
                &MetalBackendOptions::default(),
                false,
                |_| { panic!("default must not probe") }
            ),
            Some(Msl::Version3_2)
        );
    }

    #[test]
    fn either_trigger_probes_from_os_version_until_first_success() {
        for (probe_msl_version, oclp_root_patched) in [(true, false), (false, true)] {
            let options = MetalBackendOptions {
                probe_msl_version,
                ..Default::default()
            };
            let mut attempted = Vec::new();
            let selected =
                select_msl_version(Msl::Version3_2, &options, oclp_root_patched, |version| {
                    attempted.push(version);
                    version == Msl::Version3_1
                });
            assert_eq!(selected, Some(Msl::Version3_1));
            assert_eq!(attempted, [Msl::Version3_2, Msl::Version3_1]);
        }
        assert!(MSL_VERSIONS.windows(2).all(|pair| pair[0] > pair[1]));
    }

    #[test]
    fn supported_os_version_needs_only_one_probe() {
        let mut attempts = 0;
        assert_eq!(
            select_msl_version(
                Msl::Version3_2,
                &MetalBackendOptions::default(),
                true,
                |_| {
                    attempts += 1;
                    true
                }
            ),
            Some(Msl::Version3_2)
        );
        assert_eq!(attempts, 1);
    }

    #[test]
    fn exact_version_takes_precedence_and_skips_probing() {
        let options = MetalBackendOptions {
            msl_version: Some(Version::Version3_1),
            probe_msl_version: true,
            ..Default::default()
        };
        assert_eq!(
            select_msl_version(Msl::Version3_2, &options, true, |_| panic!(
                "exact mode must not probe"
            )),
            Some(Msl::Version3_1)
        );
        assert_eq!(
            select_msl_version(Msl::Version3_0, &options, true, |_| panic!(
                "invalid exact mode must not probe"
            )),
            None
        );
    }

    #[test]
    #[allow(deprecated)]
    fn total_probe_failure_does_not_select_an_unverified_version() {
        let mut attempted = Vec::new();
        assert_eq!(
            select_msl_version(
                Msl::Version4_0,
                &MetalBackendOptions::default(),
                true,
                |version| {
                    attempted.push(version);
                    false
                }
            ),
            None
        );
        assert_eq!(attempted, MSL_VERSIONS);
        assert_eq!(attempted.last(), Some(&Msl::Version1_0));
    }
}
