/*!
# Metal API internals.

## Pipeline Layout

In Metal, immediates, vertex buffers, and resources in the bind groups
are all placed together in the native resource bindings, which work similarly to D3D11:
there are tables of textures, buffers, and samplers.

We put immediates first (if any) in the table, followed by bind group 0
resources, followed by other bind groups. The vertex buffers are bound at the very
end of the VS buffer table.

!*/

#[allow(
    deprecated,
    reason = "MTLFeatureSet` is superseded by `MTLGpuFamily`.
        However, `MTLGpuFamily` is only supported starting MacOS 10.15, whereas our minimum target is MacOS 10.13,
        See https://github.com/gpuweb/gpuweb/issues/1069 for minimum spec.
        TODO: Eventually all deprecated features should be abstracted and use new api when available."
)]
mod adapter;
mod command;
mod conv;
mod device;
mod icb;
mod icb_probe;
mod library_from_metallib;
#[cfg(feature = "metal-rust")]
pub mod metal4_sync;
mod surface;
mod time;

use alloc::{
    string::{String, ToString as _},
    sync::Arc,
    vec::Vec,
};
use core::{fmt, iter, ops, ptr::NonNull};

use bitflags::bitflags;
use hashbrown::HashMap;
use naga::FastHashMap;
#[cfg(feature = "metal-rust")]
use objc2::Message;
use objc2::{
    available,
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::{ns_string, NSString};
#[cfg(feature = "metal-rust")]
use objc2_metal::{MTL4CommandQueue, MTLCommandEncoder, MTLGPUFamily, MTLResidencySet};
use objc2_metal::{
    MTLAccelerationStructure, MTLAccelerationStructureCommandEncoder, MTLArgumentBuffersTier,
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCounterSampleBuffer, MTLCullMode, MTLDepthClipMode,
    MTLDepthStencilState, MTLDevice, MTLDrawable, MTLIndexType, MTLLanguageVersion, MTLLibrary,
    MTLPrimitiveType, MTLReadWriteTextureTier, MTLRenderCommandEncoder, MTLRenderPipelineState,
    MTLRenderStages, MTLResource, MTLResourceUsage, MTLSamplerState, MTLSharedEvent, MTLSize,
    MTLTexture, MTLTextureType, MTLTriangleFillMode, MTLWinding,
};
use objc2_quartz_core::CAMetalLayer;
use wgpu_sync::{atomic, Condvar, Mutex, OnceCell, RwLock};

#[derive(Clone, Debug)]
pub struct Api;

type ResourceIndex = u32;

impl crate::Api for Api {
    const VARIANT: wgt::Backend = wgt::Backend::Metal;

    type Instance = Instance;
    type Surface = Surface;
    type Adapter = Adapter;
    type Device = Device;

    type Queue = Queue;
    type CommandEncoder = CommandEncoder;
    type CommandBuffer = CommandBuffer;

    type Buffer = Buffer;
    type Texture = Texture;
    type SurfaceTexture = SurfaceTexture;
    type TextureView = TextureView;
    type Sampler = Sampler;
    type QuerySet = QuerySet;
    type Fence = Fence;

    type BindGroupLayout = BindGroupLayout;
    type BindGroup = BindGroup;
    type PipelineLayout = PipelineLayout;
    type ShaderModule = ShaderModule;
    type RenderPipeline = RenderPipeline;
    type RayTracingPipeline = RayTracingPipeline;
    type ComputePipeline = ComputePipeline;
    type PipelineCache = PipelineCache;

    type AccelerationStructure = AccelerationStructure;

    type AdapterOptions = MetalAdapterOptions;
}

crate::impl_dyn_resource!(
    Adapter,
    AccelerationStructure,
    BindGroup,
    BindGroupLayout,
    Buffer,
    CommandBuffer,
    CommandEncoder,
    ComputePipeline,
    Device,
    Fence,
    Instance,
    PipelineCache,
    PipelineLayout,
    QuerySet,
    Queue,
    RenderPipeline,
    RayTracingPipeline,
    Sampler,
    ShaderModule,
    Surface,
    SurfaceTexture,
    Texture,
    TextureView
);

/// Provides availability information about Mac APIs.
///
/// This may include Metal features that depend only on software support.
/// Features with varying hardware support are in [`CapabilitiesQuery`]
///
/// When feature detection is only needed once, it may also be done inline.
struct OsFeatures;

impl OsFeatures {
    fn display_sync() -> bool {
        // https://developer.apple.com/documentation/quartzcore/cametallayer/displaysyncenabled
        available!(macos = 10.13) || cfg!(target_abi = "macabi")
    }
}

crate::adapter_options! {
    /// Options for enumerating Metal adapters.
    #[backend(wgt::Backend::Metal)]
    #[derive(Clone, Debug)]
    pub struct MetalAdapterOptions;
}

#[derive(Debug)]
pub struct Instance {
    flags: wgt::InstanceFlags,
    options: wgt::MetalBackendOptions,
}

impl Instance {
    pub fn create_surface_from_layer(&self, layer: &CAMetalLayer) -> Surface {
        Surface::from_layer(layer)
    }
}

impl crate::Instance for Instance {
    type A = Api;

    unsafe fn init(desc: &crate::InstanceDescriptor<'_>) -> Result<Self, crate::InstanceError> {
        profiling::scope!("Init Metal Backend");
        // We do not enable metal validation based on the validation flags as it affects the entire
        // process. Instead, we enable the validation inside the test harness itself in tests/src/native.rs.
        Ok(Instance {
            flags: desc.flags,
            options: desc.backend_options.metal.clone(),
        })
    }

    unsafe fn create_surface(
        &self,
        display_handle: raw_window_handle::RawDisplayHandle,
        window_handle: raw_window_handle::RawWindowHandle,
    ) -> Result<Surface, crate::InstanceError> {
        let layer = match (display_handle, window_handle) {
            (
                raw_window_handle::RawDisplayHandle::AppKit(_),
                raw_window_handle::RawWindowHandle::AppKit(handle),
            ) => unsafe { raw_window_metal::Layer::from_ns_view(handle.ns_view) },
            (
                raw_window_handle::RawDisplayHandle::UiKit(_),
                raw_window_handle::RawWindowHandle::UiKit(handle),
            ) => unsafe { raw_window_metal::Layer::from_ui_view(handle.ui_view) },
            _ => {
                return Err(crate::InstanceError::new(format!(
                    "window handle {window_handle:?} is not a Metal-compatible handle"
                )))
            }
        };

        // SAFETY: The layer is an initialized instance of `CAMetalLayer`, and
        // we transfer the retain count to `Retained` using `into_raw`.
        let layer = unsafe {
            Retained::from_raw(layer.into_raw().cast::<CAMetalLayer>().as_ptr()).unwrap()
        };

        Ok(Surface::new(layer))
    }

    unsafe fn enumerate_adapters(
        &self,
        _surface_hint: Option<&Surface>,
        _options: Option<&MetalAdapterOptions>,
    ) -> Vec<crate::ExposedAdapter<Api>> {
        #[cfg(feature = "metal-rust")]
        let devices = metal_rust::metal::Device::all()
            .into_iter()
            .map(|device| {
                // SAFETY: this only retains the same native device. The HAL
                // owns its retained reference and all later HAL work uses
                // resources created for this device. The temporary wrapper
                // stays on this thread and is dropped before adapter state is
                // shared across wgpu threads.
                unsafe { device.__private_ffi_device().as_mtl_device() }.retain()
            })
            .collect::<Vec<_>>();
        #[cfg(not(feature = "metal-rust"))]
        let devices = objc2_metal::MTLCopyAllDevices();
        let instance_flags = self.flags;
        let mut adapters: Vec<crate::ExposedAdapter<Api>> = devices
            .into_iter()
            .filter_map(|d| AdapterShared::expose(d, instance_flags, &self.options))
            .collect();
        adapters.sort_by_key(|ad| {
            (
                ad.adapter.shared.private_caps.low_power,
                ad.adapter.shared.private_caps.headless,
            )
        });
        adapters
    }
}

bitflags!(
    /// Similar to `MTLCounterSamplingPoint`, but a bit higher abstracted for our purposes.
    #[derive(Debug, Copy, Clone)]
    pub struct TimestampQuerySupport: u32 {
        /// On creating Metal encoders.
        const STAGE_BOUNDARIES = 1 << 1;
        /// Within existing draw encoders.
        const ON_RENDER_ENCODER = Self::STAGE_BOUNDARIES.bits() | (1 << 2);
        /// Within existing dispatch encoders.
        const ON_COMPUTE_ENCODER = Self::STAGE_BOUNDARIES.bits() | (1 << 3);
        /// Within existing blit encoders.
        const ON_BLIT_ENCODER = Self::STAGE_BOUNDARIES.bits() | (1 << 4);

        /// Within any wgpu render/compute pass.
        const INSIDE_WGPU_PASSES = Self::ON_RENDER_ENCODER.bits() | Self::ON_COMPUTE_ENCODER.bits();
    }
);

#[allow(dead_code)]
struct CapabilitiesQuery {
    msl_version: MTLLanguageVersion,
    fragment_rw_storage: bool,
    read_write_texture_tier: MTLReadWriteTextureTier,
    msaa_desktop: bool,
    msaa_apple3: bool,
    msaa_apple7: bool,
    resource_heaps: bool,
    argument_buffers: Option<MTLArgumentBuffersTier>,
    mutable_comparison_samplers: bool,
    sampler_clamp_to_border: bool,
    indirect_draw_dispatch: bool,
    base_vertex_first_instance_drawing: bool,
    dual_source_blending: bool,
    low_power: bool,
    headless: bool,
    layered_rendering: bool,
    function_specialization: bool,
    depth_clip_mode: bool,
    texture_cube_array: bool,
    supports_float_filtering: bool,
    format_depth24_stencil8: bool,
    format_depth32_stencil8_filter: bool,
    format_depth32_stencil8_none: bool,
    format_min_srgb_channels: u8,
    format_b5: bool,
    format_bc: bool,
    format_eac_etc: bool,
    format_astc: bool,
    format_astc_hdr: bool,
    format_astc_3d: bool,
    format_any8_unorm_srgb_all: bool,
    format_any8_unorm_srgb_no_write: bool,
    format_any8_snorm_all: bool,
    format_r16_norm_all: bool,
    format_r32_all: bool,
    format_r32_no_write: bool,
    format_r32float_no_write_no_filter: bool,
    format_r32float_no_filter: bool,
    format_r32float_all: bool,
    format_rgba8_srgb_all: bool,
    format_rgba8_srgb_no_write: bool,
    format_rgb10a2_unorm_all: bool,
    format_rgb10a2_unorm_no_write: bool,
    format_rgb10a2_uint_write: bool,
    format_rg11b10_all: bool,
    format_rg11b10_no_write: bool,
    format_rgb9e5_all: bool,
    format_rgb9e5_no_write: bool,
    format_rgb9e5_filter_only: bool,
    format_rg32_color: bool,
    format_rg32_color_write: bool,
    format_rg32float_all: bool,
    format_rg32float_color_blend: bool,
    format_rg32float_no_filter: bool,
    format_rgba32int_color: bool,
    format_rgba32int_color_write: bool,
    format_rgba32float_color: bool,
    format_rgba32float_color_write: bool,
    format_rgba32float_all: bool,
    format_depth16unorm: bool,
    format_depth16unorm_filter: bool,
    format_depth32float_filter: bool,
    format_depth32float_none: bool,
    format_bgr10a2_all: bool,
    format_bgr10a2_no_write: bool,
    max_textures_per_stage: (ResourceIndex, ResourceIndex),
    max_binding_array_elements: ResourceIndex,
    max_sampler_binding_array_elements: ResourceIndex,
    buffer_alignment: u64,
    constant_buffer_offset_alignment: u32,
    max_buffer_size: u64,
    max_texture_size: u64,
    max_texture_3d_size: u64,
    max_texture_layers: u64,
    max_fragment_input_components: u64,
    max_color_render_targets: u8,
    max_color_attachment_bytes_per_sample: u8,
    max_inter_stage_shader_variables: u32,
    max_threads_per_group: u32,
    max_total_threadgroup_memory: u32,
    sample_count_mask: crate::TextureFormatCapabilities,
    supports_debug_markers: bool,
    supports_binary_archives: bool,
    supports_arrays_of_textures: bool,
    supports_arrays_of_textures_write: bool,
    supports_depth_clip_control: bool,
    supports_shader_primitive_index: bool,
    has_unified_memory: Option<bool>,
    timestamp_query_support: TimestampQuerySupport,
    supports_simd_scoped_operations: bool,
    supports_cooperative_matrix: bool,
    int64: bool,
    int64_atomics_min_max: bool,
    float_atomics: bool,
    mesh_shaders: bool,
    max_task_workgroup_count: u32,
    max_mesh_workgroup_count: u32,
    max_task_payload_size: u32,
    supported_vertex_amplification_factor: u32,
    shader_barycentrics: bool,
    supports_memoryless_storage: bool,
    supports_raytracing: bool,
    shader_per_vertex: bool,
    supports_multisample_array: bool,
    /// Static preconditions for lowering multi-draws to render ICBs; see
    /// `PrivateCapabilities::indirect_command_buffers_rendering`.
    indirect_command_buffers_rendering: bool,
    indirect_command_buffers_mesh: bool,
    /// Whether `optimizeIndirectCommandBuffer` is worth a blit pass on this GPU.
    indirect_command_buffers_optimize: bool,
    supports_debug_printf: bool,
    texture_component_swizzle: bool,
}

#[derive(Debug)]
struct PrivateCapabilities {
    msl_version: MTLLanguageVersion,
    low_power: bool,
    headless: bool,
    has_unified_memory: Option<bool>,
    timestamp_query_support: TimestampQuerySupport,
    supports_memoryless_storage: bool,
    mesh_shaders: bool,
    /// Whether multi-draws may lower to render ICBs. False under
    /// `InstanceFlags::STRICT_WEBGPU_COMPLIANCE`.
    indirect_command_buffers_rendering: bool,
    indirect_command_buffers_mesh: bool,
    /// Whether `optimizeIndirectCommandBuffer` is worth a blit pass on this GPU.
    indirect_command_buffers_optimize: bool,
    supports_debug_printf: bool,
    texture_component_swizzle: bool,
}

#[derive(Debug)]
struct PrivateTextureFormatCapabilities {
    read_write_texture_tier: MTLReadWriteTextureTier,
    sample_count_mask: crate::TextureFormatCapabilities,
    int64_atomics_min_max: bool,
    msaa_desktop: bool,
    msaa_apple3: bool,
    msaa_apple7: bool,
    format_r32float_all: bool,
    format_rgba8_srgb_all: bool,
    format_rgb10a2_uint_write: bool,
    format_rgb10a2_unorm_all: bool,
    format_rg11b10_all: bool,
    format_rg32float_all: bool,
    format_rgba32float_all: bool,
    format_depth16unorm: bool,
    format_depth16unorm_filter: bool,
    format_depth32float_filter: bool,
    format_depth24_stencil8: bool,
    format_bc: bool,
    format_eac_etc: bool,
    format_astc: bool,
    format_astc_hdr: bool,
}

#[derive(Clone, Debug)]
struct PrivateDisabilities {
    /// Near depth is not respected properly on some Intel GPUs.
    broken_viewport_near_depth: bool,
    /// Multi-target clears don't appear to work properly on Intel GPUs.
    #[allow(dead_code)]
    broken_layered_clear_image: bool,
}

#[derive(Debug)]
struct Settings {
    retain_command_buffer_references: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            retain_command_buffer_references: true,
        }
    }
}

#[derive(Debug)]
struct AdapterShared {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    disabilities: PrivateDisabilities,
    private_caps: PrivateCapabilities,
    private_texture_format_caps: PrivateTextureFormatCapabilities,
    settings: Settings,
    presentation_timer: time::PresentationTimer,
    instance_flags: wgt::InstanceFlags,
    use_debug_printf: atomic::AtomicBool,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(AdapterShared: Send, Sync);

impl AdapterShared {
    fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        capabilities_query: &CapabilitiesQuery,
        instance_flags: wgt::InstanceFlags,
    ) -> Self {
        let mut private_caps = capabilities_query.private_capabilities();
        // Firefox and Deno set `STRICT_WEBGPU_COMPLIANCE`; for them the ICB
        // lowering does no work at all, not even at device creation.
        if instance_flags.contains(wgt::InstanceFlags::STRICT_WEBGPU_COMPLIANCE) {
            private_caps.indirect_command_buffers_rendering = false;
            private_caps.indirect_command_buffers_mesh = false;
        }
        let private_texture_format_caps = capabilities_query.private_texture_format_capabilities();
        log::debug!("{private_caps:#?}");
        log::debug!("{private_texture_format_caps:#?}");

        Self {
            disabilities: PrivateDisabilities::new(&device),
            private_caps,
            private_texture_format_caps,
            device,
            settings: Settings::default(),
            presentation_timer: time::PresentationTimer::new(),
            instance_flags,
            use_debug_printf: atomic::AtomicBool::new(false),
        }
    }

    /// Label for a Metal object this backend creates on its own behalf.
    /// wgpu-core already drops the labels it hands down under
    /// [`wgt::InstanceFlags::DISCARD_HAL_LABELS`]; this applies the same flag
    /// to the backend's own.
    fn hal_label(&self, label: &str) -> Option<Retained<NSString>> {
        (!self
            .instance_flags
            .contains(wgt::InstanceFlags::DISCARD_HAL_LABELS))
        .then(|| NSString::from_str(label))
    }

    fn expose(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        instance_flags: wgt::InstanceFlags,
        options: &wgt::MetalBackendOptions,
    ) -> Option<crate::ExposedAdapter<Api>> {
        let oclp_root_patched = cfg!(target_os = "macos")
            && std::path::Path::new("/System/Library/CoreServices/OpenCore-Legacy-Patcher.plist")
                .exists();
        autoreleasepool(|_| {
            let name = device.name().to_string();
            let capabilities_query = CapabilitiesQuery::query(&device, options, oclp_root_patched)?;
            let shared = AdapterShared::new(device, &capabilities_query, instance_flags);
            let capabilities = capabilities_query.capabilities(instance_flags);
            let features = capabilities_query.features(&capabilities);
            Some(crate::ExposedAdapter {
                info: wgt::AdapterInfo {
                    name,
                    // These are hardcoded based on typical values for Metal devices
                    //
                    // See <https://github.com/gpuweb/gpuweb/blob/main/proposals/subgroups.md#adapter-info>
                    // for more information.
                    subgroup_min_size: 4,
                    subgroup_max_size: 64,
                    transient_saves_memory: Some(shared.private_caps.supports_memoryless_storage),
                    queue_families: vec![wgt::QueueFamilyInfo {
                        capabilities: wgt::QueueFlags::all(),
                        num_queues: 1,
                    }],
                    ..wgt::AdapterInfo::new(shared.private_caps.device_type(), wgt::Backend::Metal)
                },
                features,
                capabilities,
                adapter: Adapter::new(Arc::new(shared)),
            })
        })
    }
}

#[derive(Debug)]
pub struct Adapter {
    shared: Arc<AdapterShared>,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(Adapter: Send, Sync);

#[derive(Debug)]
pub struct Queue {
    shared: Arc<QueueShared>,
    timestamp_period: f32,
    /// The device's ICB lowering state, whose pool every submission trims;
    /// see [`icb::IcbContext::release_idle`]. `None` for a queue wrapped from
    /// a raw handle, whose device then only trims when an ICB comes back.
    icb: Option<Arc<icb::IcbContext>>,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(Queue: Send, Sync);

#[cfg(feature = "metal-rust")]
fn supports_metal4(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    available!(macos = 26.0, ios = 26.0, tvos = 26.0, visionos = 26.0)
        && device.supportsFamily(MTLGPUFamily::Metal4)
}

impl Queue {
    #[cfg(feature = "metal-rust")]
    unsafe fn submit_metal4_timeline(
        &self,
        command_buffers: &[&CommandBuffer],
        signal_fence: &Fence,
        signal_value: crate::FenceValue,
        timeline: &mut Metal4QueueTimeline,
    ) -> Result<(), crate::DeviceError> {
        if timeline.failed.load(atomic::Ordering::Acquire)
            || signal_fence.failed.load(atomic::Ordering::Acquire)
        {
            return Err(crate::DeviceError::Lost);
        }
        let next = timeline
            .value
            .checked_add(1)
            .ok_or(crate::DeviceError::Lost)?;
        let raw_device = self.shared.raw.device();
        let relay_done = raw_device
            .newSharedEvent()
            .ok_or(crate::DeviceError::OutOfMemory)?;
        let relay_cb = self
            .shared
            .raw
            .commandBufferWithUnretainedReferences()
            .ok_or(crate::DeviceError::Lost)?;
        let progress_cb = self
            .shared
            .raw
            .commandBufferWithUnretainedReferences()
            .ok_or(crate::DeviceError::Lost)?;
        let completion_queue = timeline.completion_queue.clone();
        let finish_cb = completion_queue
            .commandBufferWithUnretainedReferences()
            .ok_or(crate::DeviceError::Lost)?;
        let timeline_event = timeline
            .fence
            .shared_event
            .as_ref()
            .ok_or(crate::DeviceError::Lost)?;
        if timeline.value != 0 {
            relay_cb.encodeWaitForEvent_value(timeline.surface_progress.as_ref(), timeline.value);
        }
        for command in command_buffers {
            if command.submission_gate.is_none() {
                return Err(crate::DeviceError::Lost);
            }
        }

        // Keep events alive until the final unretained command buffer completes.
        let event_owner = |event| {
            Arc::new(Fence {
                sync: Arc::new((wgpu_sync::CondvarMutex::new(0), Condvar::new())),
                shared_event: Some(event),
                failed: Arc::new(atomic::AtomicBool::new(false)),
            })
        };
        let mut event_owners = vec![
            Arc::clone(&timeline.fence),
            event_owner(relay_done.clone()),
            event_owner(timeline.surface_progress.clone()),
        ];
        if let Some(event) = &signal_fence.shared_event {
            event_owners.push(event_owner(event.clone()));
        }

        // Prepare every fallback before submitting any Metal 4 work. Once the
        // first native queue is committed, no later preparation error may leave
        // an earlier queue blocked on a gate which will never be signaled.
        for command in command_buffers {
            if !command.deferred_transfers.is_empty() {
                let encoder = command
                    .raw
                    .blitCommandEncoder()
                    .ok_or(crate::DeviceError::Lost)?;
                for transfer in &command.deferred_transfers {
                    transfer.encode_legacy(&encoder);
                }
                encoder.endEncoding();
            }
        }
        let mut selected: Vec<_> = command_buffers
            .iter()
            .map(|command| command.raw.clone())
            .collect();
        let mut plans = Vec::with_capacity(command_buffers.len());
        for command in command_buffers {
            let is_compute = command.compute_candidate.is_some();
            let is_render = command.render_candidate.is_some();
            // SAFETY: candidates retain the originating device's resources and the relay orders use.
            let encoded = if let Some(candidate) = &command.render_candidate {
                unsafe { candidate.encode(&raw_device) }.map(Some)
            } else if let Some(candidate) = &command.compute_candidate {
                unsafe { candidate.encode(&raw_device) }.map(Some)
            } else {
                unsafe { command.metal4_encode_transfers_on(&raw_device) }
            };
            let Ok(Some(encoded)) = encoded else {
                plans.push(None);
                continue;
            };
            let placeholder = self
                .shared
                .raw
                .commandBufferWithUnretainedReferences()
                .ok_or(crate::DeviceError::Lost)?;
            placeholder.encodeWaitForEvent_value(
                command
                    .submission_gate
                    .as_ref()
                    .expect("checked gate")
                    .as_ref(),
                1,
            );
            // SAFETY: this queue owns the live native device.
            let native = metal_rust::Device::from_ffi_device(unsafe {
                metal_rust_ffi::Device::from_mtl_device(&raw_device)
            });
            let (Ok(done), Ok(progress)) = (native.new_shared_event(), native.new_shared_event())
            else {
                plans.push(None);
                continue;
            };
            let gate = command
                .submission_gate
                .as_ref()
                .expect("checked gate")
                .clone();
            // SAFETY: the shared event is retained and originates from this device.
            let gate = unsafe {
                metal_rust_ffi::__private::objects::metal::SharedEvent::from_retained_mtl_shared_event(gate)
            };
            let gate = metal_rust::metal::SharedEvent::from_ffi_shared_event(gate);
            let done_ffi = done.into_ffi();
            // SAFETY: the wrapper owns the same retained native shared event.
            let done_raw = unsafe { done_ffi.as_mtl_shared_event() }.retain();
            plans.push(Some((
                is_compute,
                is_render,
                encoded,
                placeholder,
                gate,
                done_raw,
                progress,
                command
                    .render_candidate
                    .as_ref()
                    .and_then(|candidate| candidate.surface.clone()),
            )));
        }
        let mut feedback_events = Vec::new();
        let mut queue_usable = true;
        for (index, plan) in plans.into_iter().enumerate() {
            let Some((
                is_compute,
                is_render,
                encoded,
                placeholder,
                gate,
                done_raw,
                progress,
                surface,
            )) = plan
            else {
                continue;
            };
            if !queue_usable {
                continue;
            }
            // SAFETY: the retained native queue belongs to this device. Its ordering
            // is serialized by the timeline mutex; this thread-local wrapper never crosses threads.
            let native_queue = metal_rust::metal4::CommandQueue::from_ffi_command_queue(unsafe {
                metal_rust_ffi::Metal4CommandQueue::from_mtl4_command_queue(&timeline.native_queue)
            });
            // Schedule each wait immediately before its command, not all waits at
            // once: later gates depend on completion of earlier commands.
            if native_queue.wait_for_event(&gate.as_event(), 1).is_err() {
                continue;
            }
            let mut frame = surface.as_ref().map(|surface| surface.lock());
            let surface_resources = match frame.as_ref() {
                Some(frame) => match frame.import() {
                    Some(resources) => Some(resources),
                    None => continue,
                },
                None => None,
            };
            if let Some((drawable, residency)) = &surface_resources {
                if native_queue.add_layer_residency_set(residency).is_err() {
                    continue;
                }
                if native_queue.wait_for_drawable(drawable).is_err() {
                    let _ = native_queue.remove_layer_residency_set(residency);
                    continue;
                }
            }
            let callback_event = event_owner(done_raw.clone());
            event_owners.push(Arc::clone(&callback_event));
            let queue_failed = Arc::clone(&timeline.failed);
            let fence_failed = Arc::clone(&signal_fence.failed);
            if native_queue
                .submit_with_callback(vec![encoded], None, move |result| {
                    if result.is_err() {
                        queue_failed.store(true, atomic::Ordering::Release);
                        fence_failed.store(true, atomic::Ordering::Release);
                    }
                    if let Some(event) = &callback_event.shared_event {
                        event.setSignaledValue(1);
                    }
                })
                .is_ok()
            {
                if let Some(frame) = frame.as_mut() {
                    frame.used = true;
                }
                // GPU progress must not depend on the CPU feedback callback: a
                // later queue wait can otherwise prevent that callback firing.
                // Final fence publication still waits for feedback separately.
                if native_queue.signal_event(&progress.as_event(), 1).is_ok() {
                    let progress_ffi = progress.into_ffi();
                    // SAFETY: this wrapper owns the same retained shared event.
                    let progress_raw = unsafe { progress_ffi.as_mtl_shared_event() }.retain();
                    placeholder.encodeWaitForEvent_value(progress_raw.as_ref(), 1);
                    event_owners.push(event_owner(progress_raw));
                } else {
                    // No later native waits may be queued if we need the CPU
                    // callback for progress; remaining commands use fallbacks.
                    queue_usable = false;
                    placeholder.encodeWaitForEvent_value(done_raw.as_ref(), 1);
                }
                feedback_events.push(done_raw);
                if is_render {
                    self.shared
                        .metal4_render_submissions
                        .fetch_add(1, atomic::Ordering::AcqRel);
                } else if is_compute {
                    self.shared
                        .metal4_compute_submissions
                        .fetch_add(1, atomic::Ordering::AcqRel);
                } else {
                    self.shared
                        .metal4_submissions
                        .fetch_add(1, atomic::Ordering::AcqRel);
                }
                selected[index] = placeholder;
            }
            if let Some((_, residency)) = &surface_resources {
                if native_queue.remove_layer_residency_set(residency).is_err() {
                    timeline.failed.store(true, atomic::Ordering::Release);
                    signal_fence.failed.store(true, atomic::Ordering::Release);
                }
            }
        }

        {
            let mut waits = self.shared.pending_waits.lock();
            for (event, value) in waits.drain(..) {
                relay_cb.encodeWaitForEvent_value(event.as_ref(), value);
                event_owners.push(event_owner(event));
            }
        }
        if let Some(first) = command_buffers.first() {
            relay_cb.encodeSignalEvent_value(
                first
                    .submission_gate
                    .as_ref()
                    .expect("checked gate")
                    .as_ref(),
                1,
            );
        }
        for (index, command) in command_buffers.iter().enumerate() {
            let gate = command.submission_gate.as_ref().expect("checked gate");
            event_owners.push(event_owner(gate.clone()));
            selected[index].encodeSignalEvent_value(gate.as_ref(), 2);
            if let Some(next_command) = command_buffers.get(index + 1) {
                let next_gate = next_command.submission_gate.as_ref().expect("checked gate");
                selected[index].encodeSignalEvent_value(next_gate.as_ref(), 1);
            }
            progress_cb.encodeWaitForEvent_value(gate.as_ref(), 2);
        }
        relay_cb.encodeSignalEvent_value(relay_done.as_ref(), 1);
        progress_cb.encodeWaitForEvent_value(relay_done.as_ref(), 1);
        // GPU progress must not wait for CPU feedback: a later native queue
        // wait may otherwise prevent the earlier feedback callback from firing.
        progress_cb.encodeSignalEvent_value(timeline.surface_progress.as_ref(), next);
        // A separate serial queue publishes fences in order after feedback.
        finish_cb.encodeWaitForEvent_value(timeline.surface_progress.as_ref(), next);
        for feedback in &feedback_events {
            finish_cb.encodeWaitForEvent_value(feedback.as_ref(), 1);
        }
        if let Some(event) = &signal_fence.shared_event {
            finish_cb.encodeSignalEvent_value(event.as_ref(), signal_value);
        }
        finish_cb.encodeSignalEvent_value(timeline_event.as_ref(), next);
        {
            let mut signals = self.shared.pending_signals.lock();
            for (event, value) in signals.drain(..) {
                finish_cb.encodeSignalEvent_value(event.as_ref(), value);
                event_owners.push(event_owner(event));
            }
        }
        // Event signals can unblock another queue before the signaling command
        // buffer has fully completed. Retain every event independently until
        // each unretained-reference command buffer has actually completed.
        for command in iter::once(&relay_cb)
            .chain(selected.iter())
            .chain(iter::once(&progress_cb))
        {
            let owners = event_owners.clone();
            let keepalive = block2::RcBlock::new(move |_cmd_buf| {
                let _ = &owners;
            });
            // SAFETY: Metal copies the handler and invokes it after this command completes.
            unsafe {
                command.addCompletedHandler(block2::RcBlock::as_ptr(&keepalive));
            }
        }
        let fence_sync = Arc::clone(&signal_fence.sync);
        let block = block2::RcBlock::new(move |_cmd_buf| {
            let _keep_events_alive = &event_owners;
            let _keep_queue_alive = &completion_queue;
            let mut value = fence_sync.0.lock();
            *value = (*value).max(signal_value);
            drop(value);
            fence_sync.1.notify_all();
        });
        // SAFETY: the block remains retained by Metal until this command buffer completes.
        unsafe { finish_cb.addCompletedHandler(block2::RcBlock::as_ptr(&block)) };
        relay_cb.commit();
        for (index, command) in selected.iter().enumerate() {
            command.commit();
            // A substituted compute buffer leaves the original uncommitted; its
            // Drop implementation owns the corresponding accounting decrement.
            if core::ptr::eq(&**command, &*command_buffers[index].raw) {
                let previous = self
                    .shared
                    .command_buffer_created_not_submitted
                    .fetch_sub(1, atomic::Ordering::AcqRel);
                debug_assert!(previous > 0);
            }
        }
        progress_cb.commit();
        finish_cb.commit();
        timeline.value = next;
        Ok(())
    }

    pub unsafe fn queue_from_raw(
        raw: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        timestamp_period: f32,
    ) -> Self {
        Self {
            shared: Arc::new(QueueShared::new(raw)),
            timestamp_period,
            icb: None,
        }
    }

    pub fn as_raw(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.shared.raw
    }

    /// Whether the OS and device support Metal 4, independent of queue initialization.
    #[cfg(feature = "metal-rust")]
    pub fn metal4_supported(&self) -> bool {
        supports_metal4(&self.shared.raw.device())
    }

    /// Whether this queue initialized its native Metal 4 submission timeline.
    #[cfg(feature = "metal-rust")]
    pub fn metal4_available(&self) -> bool {
        self.shared.metal4_timeline.lock().is_some()
    }

    /// Number of transfer batches submitted through the Metal 4 queue.
    #[cfg(feature = "metal-rust")]
    pub fn metal4_transfer_submissions(&self) -> u64 {
        self.shared
            .metal4_submissions
            .load(atomic::Ordering::Acquire)
    }

    /// Number of compute batches submitted through Metal 4.
    #[cfg(feature = "metal-rust")]
    pub fn metal4_compute_submissions(&self) -> u64 {
        self.shared
            .metal4_compute_submissions
            .load(atomic::Ordering::Acquire)
    }

    /// Number of render batches submitted through Metal 4.
    #[cfg(feature = "metal-rust")]
    pub fn metal4_render_submissions(&self) -> u64 {
        self.shared
            .metal4_render_submissions
            .load(atomic::Ordering::Acquire)
    }

    /// Enables opt-in counting of drawables actually reported as presented.
    #[cfg(feature = "metal-rust")]
    pub fn enable_present_feedback(&self) {
        self.shared
            .present_feedback_enabled
            .store(true, atomic::Ordering::Release);
    }

    /// Number of drawable presentation callbacks, including skipped frames.
    #[cfg(feature = "metal-rust")]
    pub fn present_callbacks(&self) -> u64 {
        self.shared
            .present_callbacks
            .load(atomic::Ordering::Acquire)
    }

    /// Number of drawables with a nonzero on-screen presentation time.
    #[cfg(feature = "metal-rust")]
    pub fn presented_drawables(&self) -> u64 {
        self.shared
            .presented_drawables
            .load(atomic::Ordering::Acquire)
    }

    /// Enable strict GPU-side ordering for [`Self::add_wait_event`].
    ///
    /// By default, `add_wait_event` encodes the wait on a separate
    /// internal command buffer. Metal allows independent command
    /// buffers in a queue to overlap on the GPU, so a wait CB does
    /// not strictly gate subsequent user command buffers when those
    /// CBs share no Metal-tracked resources with it. Single-stream
    /// pipelines often serialize anyway because the GPU has no other
    /// concurrent work to fill the slot, but mixed workloads (decode
    /// + compute + render) can race.
    ///
    /// When enabled, every [`crate::CommandEncoder::begin_encoding`]
    /// pre-encodes a wait on a unique `MTLSharedEvent` at the start
    /// of the new command buffer; [`crate::Queue::submit`] signals only
    /// the gates belonging to that submission after its external waits.
    ///
    /// Costs one extra `encodeWaitForEvent` per command buffer plus
    /// one extra internal command buffer per submit on this queue.
    /// Other queues are unaffected.
    ///
    /// Idempotent. Cannot be disabled - once enabled, the queue stays
    /// in strict mode for its lifetime, since command buffers already
    /// encoded would be stranded if the relay stopped firing.
    pub fn enable_strict_event_sync(&self) -> Result<(), crate::DeviceError> {
        if self.shared.relay.get().is_some() {
            return Ok(());
        }
        let _ = self.shared.relay.set(Relay);
        Ok(())
    }

    /// Stages a native shared event wait for the next submission.
    ///
    /// # Safety
    /// The event must belong to this device; submitters must be externally serialized
    /// and strict event synchronization enabled before consumer encoding.
    #[cfg(feature = "metal-rust")]
    pub unsafe fn add_metal_rust_wait(
        &self,
        event: &metal_rust_ffi::__private::objects::metal::SharedEvent,
        value: u64,
    ) {
        // SAFETY: the caller ensures device identity and ordering.
        let event = unsafe { event.as_mtl_shared_event() }.retain();
        self.add_wait_event(event, value);
    }

    /// Stage an `MTLCommandBuffer::encodeWaitForEvent(event, value)` for
    /// the next [`crate::Queue::submit`]. Lets external producers be waited
    /// on without a CPU block.
    ///
    /// By default the wait is encoded onto a dedicated internal command
    /// buffer committed before the submit's user CBs - best-effort under
    /// cross-CB GPU concurrency, see [`Self::enable_strict_event_sync`]
    /// for strict gating. With strict mode enabled, the wait is chained
    /// through events belonging to the submitted command buffers.
    ///
    /// Staging is queue-wide, not per-thread or per-submit: any
    /// `add_wait_event` call is consumed by whichever
    /// [`crate::Queue::submit`] runs next on this queue. If you stage
    /// events from multiple threads, coordinate the staging and the
    /// submit yourself, or another thread's submit may drain your
    /// pending waits.
    pub fn add_wait_event(&self, event: Retained<ProtocolObject<dyn MTLSharedEvent>>, value: u64) {
        self.shared.pending_waits.lock().push((event, value));
    }

    /// Remove `event` from the pending wait list if it is still present.
    /// Returns `true` if it was found and removed.
    pub fn remove_wait_event(&self, event: &ProtocolObject<dyn MTLSharedEvent>) -> bool {
        let target: *const ProtocolObject<dyn MTLSharedEvent> = event;
        let mut waits = self.shared.pending_waits.lock();
        let before = waits.len();
        waits.retain(|(e, _)| Retained::as_ptr(e) != target);
        waits.len() != before
    }

    /// Stages a Metal-Rust shared event signal for the next submission.
    ///
    /// # Safety
    /// The event must belong to this device and submission must be externally serialized.
    #[cfg(feature = "metal-rust")]
    pub unsafe fn add_metal_rust_signal(
        &self,
        event: &metal_rust_ffi::__private::objects::metal::SharedEvent,
        value: u64,
    ) {
        // SAFETY: the caller ensures device identity and submission ordering.
        let event = unsafe { event.as_mtl_shared_event() }.retain();
        self.add_signal_event(event, value);
    }

    /// Stage an `MTLCommandBuffer::encodeSignalEvent(event, value)` for
    /// the next [`crate::Queue::submit`]. The signal is encoded after
    /// the submit's own completion signal, so a foreign API waiting on
    /// `(event, value)` observes the wgpu work as done.
    ///
    /// Staging is queue-wide, not per-thread or per-submit: see
    /// [`Self::add_wait_event`] for the threading caveat.
    pub fn add_signal_event(
        &self,
        event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
        value: u64,
    ) {
        self.shared.pending_signals.lock().push((event, value));
    }

    /// Remove `event` from the pending signal list if it is still present.
    /// Returns `true` if it was found and removed.
    pub fn remove_signal_event(&self, event: &ProtocolObject<dyn MTLSharedEvent>) -> bool {
        let target: *const ProtocolObject<dyn MTLSharedEvent> = event;
        let mut signals = self.shared.pending_signals.lock();
        let before = signals.len();
        signals.retain(|(e, _)| Retained::as_ptr(e) != target);
        signals.len() != before
    }
}

/// Independently retained shared event for a serialized external GPU handoff.
#[cfg(feature = "metal-rust")]
#[derive(Clone, Debug)]
pub struct ExternalSharedEvent {
    raw: Retained<ProtocolObject<dyn MTLSharedEvent>>,
}

#[cfg(feature = "metal-rust")]
impl ExternalSharedEvent {
    /// Retains the shared event independently of its Metal-Rust wrapper.
    ///
    /// # Safety
    /// Every queue using this event must belong to its originating Metal device.
    pub unsafe fn from_metal_rust(event: &metal_rust::metal::SharedEvent) -> Self {
        let event = event.clone().into_ffi();
        // SAFETY: the FFI owner retains a live MTLSharedEvent.
        let raw = unsafe { event.as_mtl_shared_event() }.retain();
        Self { raw }
    }

    /// Stages the event for the immediately following submission.
    ///
    /// # Safety
    /// The event must belong to the queue's device. The caller must enable strict
    /// event synchronization before encoding consumers and serialize this with submit.
    pub unsafe fn stage_wait(&self, queue: &Queue, value: u64) {
        queue.add_wait_event(self.raw.clone(), value);
    }

    /// Removes a staged event if the submission failed before consuming it.
    ///
    /// # Safety
    /// The caller must hold the same submission lock used for staging.
    pub unsafe fn remove_wait(&self, queue: &Queue) -> bool {
        queue.remove_wait_event(&self.raw)
    }
}

type PendingEvents = Mutex<Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>>;

/// Enables per-command-buffer event gates for external synchronization.
#[derive(Debug)]
struct Relay;

#[derive(Debug)]
pub struct QueueShared {
    raw: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    // Tracks command buffers created via `CommandEncoder::begin_encoding` that
    // have not yet been submitted or discarded. Used to proactively fail
    // before hitting Metal's `maxCommandBufferCount`.
    //
    // (In a few places we call `.commandBuffer{,WithUnretainedReferences}` directly
    // to create command buffers for internal purposes. In those cases we always
    // commit the buffer immediately, so we don't adjust the counter for them.)
    command_buffer_created_not_submitted: atomic::AtomicUsize,
    pending_waits: PendingEvents,
    pending_signals: PendingEvents,
    relay: OnceCell<Relay>,
    #[cfg(feature = "metal-rust")]
    metal4_timeline: Mutex<Option<Metal4QueueTimeline>>,
    #[cfg(feature = "metal-rust")]
    metal4_submissions: atomic::AtomicU64,
    #[cfg(feature = "metal-rust")]
    metal4_compute_submissions: atomic::AtomicU64,
    #[cfg(feature = "metal-rust")]
    metal4_render_submissions: atomic::AtomicU64,
    #[cfg(feature = "metal-rust")]
    present_feedback_enabled: atomic::AtomicBool,
    #[cfg(feature = "metal-rust")]
    presented_drawables: Arc<atomic::AtomicU64>,
    #[cfg(feature = "metal-rust")]
    present_callbacks: Arc<atomic::AtomicU64>,
}

#[cfg(feature = "metal-rust")]
#[derive(Debug)]
struct Metal4QueueTimeline {
    native_queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    completion_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    surface_progress: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    fence: Arc<Fence>,
    value: u64,
    failed: Arc<atomic::AtomicBool>,
}

impl QueueShared {
    fn new(raw: Retained<ProtocolObject<dyn MTLCommandQueue>>) -> Self {
        let relay = OnceCell::new();
        #[cfg(feature = "metal-rust")]
        let metal4_timeline = {
            let device = raw.device();
            let supported = supports_metal4(&device);
            let event = if supported {
                device.newSharedEvent()
            } else {
                None
            };
            let native_queue = if supported {
                // SAFETY: this live native device owns the legacy queue and its Metal 4 queue.
                let native = metal_rust::Device::from_ffi_device(unsafe {
                    metal_rust_ffi::Device::from_mtl_device(&device)
                });
                native.new_mtl4_command_queue().ok().map(|queue| {
                    // SAFETY: the wrapper remains on this thread; retain the thread-safe native queue.
                    unsafe { queue.as_ffi_command_queue().as_mtl4_command_queue() }.retain()
                })
            } else {
                None
            };
            let surface_progress = if supported {
                device.newSharedEvent()
            } else {
                None
            };
            let completion_queue = if supported {
                device.newCommandQueue()
            } else {
                None
            };
            event
                .zip(native_queue)
                .zip(surface_progress)
                .zip(completion_queue)
                .map(
                    |(((event, native_queue), surface_progress), completion_queue)| {
                        let _ = relay.set(Relay);
                        Metal4QueueTimeline {
                            native_queue,
                            completion_queue,
                            surface_progress,
                            fence: Arc::new(Fence {
                                sync: Arc::new((wgpu_sync::CondvarMutex::new(0), Condvar::new())),
                                shared_event: Some(event),
                                failed: Arc::new(atomic::AtomicBool::new(false)),
                            }),
                            value: 0,
                            failed: Arc::new(atomic::AtomicBool::new(false)),
                        }
                    },
                )
        };
        Self {
            raw,
            command_buffer_created_not_submitted: atomic::AtomicUsize::new(0),
            pending_waits: Mutex::new(Vec::new()),
            pending_signals: Mutex::new(Vec::new()),
            relay,
            #[cfg(feature = "metal-rust")]
            metal4_timeline: Mutex::new(metal4_timeline),
            #[cfg(feature = "metal-rust")]
            metal4_submissions: atomic::AtomicU64::new(0),
            #[cfg(feature = "metal-rust")]
            metal4_compute_submissions: atomic::AtomicU64::new(0),
            #[cfg(feature = "metal-rust")]
            metal4_render_submissions: atomic::AtomicU64::new(0),
            #[cfg(feature = "metal-rust")]
            present_feedback_enabled: atomic::AtomicBool::new(false),
            #[cfg(feature = "metal-rust")]
            presented_drawables: Arc::new(atomic::AtomicU64::new(0)),
            #[cfg(feature = "metal-rust")]
            present_callbacks: Arc::new(atomic::AtomicU64::new(0)),
        }
    }
}

#[derive(Debug)]
pub struct Device {
    shared: Arc<AdapterShared>,
    features: wgt::Features,
    counters: Arc<wgt::HalCounters>,
    limits: wgt::Limits,
    /// Set up when the device is opened; `None` when multi-draws keep the
    /// per-draw loop. See [`icb::IcbContext::new`].
    icb: Option<Arc<icb::IcbContext>>,
}

#[derive(Debug)]
pub struct Surface {
    render_layer: Mutex<Retained<CAMetalLayer>>,
    swapchain_format: RwLock<Option<wgt::TextureFormat>>,
    extent: RwLock<wgt::Extent3d>,
    #[cfg(feature = "metal-rust")]
    metal4_presentations: Arc<(wgpu_sync::CondvarMutex<usize>, Condvar)>,
    /// Whether the hosting window has been visible at some point, see `acquire_texture`.
    #[cfg(target_os = "macos")]
    has_been_visible: atomic::AtomicBool,
}

unsafe impl Send for Surface {}
unsafe impl Sync for Surface {}

/// Frame-local native object identities. The owning SurfaceTexture retains both
/// objects until `active` is cleared under this mutex on present or discard.
#[cfg(feature = "metal-rust")]
#[derive(Debug)]
struct Metal4SurfaceFrame {
    active: bool,
    used: bool,
    drawable: usize,
    residency: usize,
}

#[cfg(feature = "metal-rust")]
impl Metal4SurfaceFrame {
    fn import(
        &self,
    ) -> Option<(
        metal_rust::quartz_core::Drawable,
        metal_rust::quartz_core::LayerResidencySet,
    )> {
        if !self.active {
            return None;
        }
        // SAFETY: active is protected by the frame mutex; the owning SurfaceTexture
        // retains both native objects until it clears active under the same mutex.
        let drawable = unsafe {
            &*(self.drawable as *const ProtocolObject<dyn objc2_quartz_core::CAMetalDrawable>)
        };
        // SAFETY: same frame-lifetime and lock invariant as the drawable above.
        let residency = unsafe { &*(self.residency as *const ProtocolObject<dyn MTLResidencySet>) };
        // SAFETY: these are the live objects acquired from the same configured
        // layer. The queue controls ordering, residency, and a single presentation.
        let drawable = unsafe { metal_rust_ffi::Drawable::from_cametal_drawable(drawable) };
        // SAFETY: this is the layer-owned immutable set on the originating device.
        let residency =
            unsafe { metal_rust_ffi::LayerResidencySet::from_mtl_layer_residency_set(residency) };
        Some((
            metal_rust::quartz_core::Drawable::from_ffi_drawable(drawable),
            metal_rust::quartz_core::LayerResidencySet::from_ffi_layer_residency_set(residency),
        ))
    }
}

#[derive(Debug)]
pub struct SurfaceTexture {
    texture: Texture,
    // Useful for UI-intensive applications that are sensitive to
    // window resizing.
    drawable: Retained<ProtocolObject<dyn MTLDrawable>>,
    present_with_transaction: bool,
    #[cfg(feature = "metal-rust")]
    _metal4_residency: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
}

#[cfg(feature = "metal-rust")]
impl Drop for SurfaceTexture {
    fn drop(&mut self) {
        if let Some(frame) = &self.texture.metal4_frame {
            frame.lock().active = false;
        }
    }
}

impl crate::DynSurfaceTexture for SurfaceTexture {}

impl core::borrow::Borrow<Texture> for SurfaceTexture {
    fn borrow(&self) -> &Texture {
        &self.texture
    }
}

impl core::borrow::Borrow<dyn crate::DynTexture> for SurfaceTexture {
    fn borrow(&self) -> &dyn crate::DynTexture {
        &self.texture
    }
}

unsafe impl Send for SurfaceTexture {}
unsafe impl Sync for SurfaceTexture {}

impl crate::Queue for Queue {
    type A = Api;

    unsafe fn submit(
        &self,
        command_buffers: &[&CommandBuffer],
        _surface_textures: &[&SurfaceTexture],
        (signal_fence, signal_value): (&Fence, crate::FenceValue),
    ) -> Result<(), crate::DeviceError> {
        if let Some(ref icb) = self.icb {
            icb.release_idle();
        }
        autoreleasepool(|_| {
            #[cfg(feature = "metal-rust")]
            {
                let mut timeline = self.shared.metal4_timeline.lock();
                if let Some(timeline) = timeline.as_mut() {
                    // SAFETY: HAL requires these command buffers and fence to belong to this queue.
                    return unsafe {
                        self.submit_metal4_timeline(
                            command_buffers,
                            signal_fence,
                            signal_value,
                            timeline,
                        )
                    };
                }
            }
            #[cfg(feature = "metal-rust")]
            for command in command_buffers {
                if !command.deferred_transfers.is_empty() {
                    let encoder = command
                        .raw
                        .blitCommandEncoder()
                        .ok_or(crate::DeviceError::Lost)?;
                    for transfer in &command.deferred_transfers {
                        transfer.encode_legacy(&encoder);
                    }
                    encoder.endEncoding();
                }
            }
            {
                let mut waits = self.shared.pending_waits.lock();
                let has_gates = command_buffers
                    .iter()
                    .any(|cb| cb.submission_gate.is_some());
                if has_gates || !waits.is_empty() {
                    // Draining pending waits can release the caller's last event reference.
                    // Have this small synchronization buffer retain its events until completion.
                    let wait_cb = self
                        .shared
                        .raw
                        .commandBuffer()
                        .ok_or(crate::DeviceError::Lost)?;
                    wait_cb.setLabel(Some(ns_string!("(wgpu internal) Wait")));
                    for (event, value) in waits.drain(..) {
                        wait_cb.encodeWaitForEvent_value(event.as_ref(), value);
                    }
                    for cb in command_buffers {
                        if let Some(gate) = &cb.submission_gate {
                            wait_cb.encodeSignalEvent_value(gate.as_ref(), 1);
                        }
                    }
                    wait_cb.commit();
                }
            }

            let extra_command_buffer = {
                let fence_sync = Arc::clone(&signal_fence.sync);
                let raw = match command_buffers.last() {
                    Some(&cmd_buf) => cmd_buf.raw.clone(),
                    None => {
                        // We do not bother adjusting `command_buffer_created_not_submitted`
                        // because we immediately commit this buffer.
                        self.shared
                            .raw
                            .commandBufferWithUnretainedReferences()
                            .ok_or(crate::DeviceError::Lost)?
                    }
                };
                raw.setLabel(Some(ns_string!("(wgpu internal) Signal")));
                // The last user command buffer may use unretained references.
                let signals = core::mem::take(&mut *self.shared.pending_signals.lock());
                let signal_event = signal_fence.shared_event.clone();
                if let Some(shared_event) = &signal_event {
                    raw.encodeSignalEvent_value(shared_event.as_ref(), signal_value);
                }
                for (event, value) in &signals {
                    raw.encodeSignalEvent_value(event.as_ref(), *value);
                }
                let block = block2::RcBlock::new(move |_cmd_buf| {
                    let _keep_alive = (&signals, &signal_event);
                    let mut value = fence_sync.0.lock();
                    *value = (*value).max(signal_value);
                    drop(value);
                    fence_sync.1.notify_all();
                });

                unsafe { raw.addCompletedHandler(block2::RcBlock::as_ptr(&block)) };

                // only return an extra one if it's extra
                match command_buffers.last() {
                    Some(_) => None,
                    None => Some(raw),
                }
            };

            for cmd_buffer in command_buffers {
                cmd_buffer.raw.commit();
                // One command buffer per `end_encoding` call moves from the
                // "created but not yet submitted" bucket into the submitted
                // set, so update the counter.
                let previous = self
                    .shared
                    .command_buffer_created_not_submitted
                    .fetch_sub(1, atomic::Ordering::AcqRel);
                debug_assert!(previous > 0);
            }

            if let Some(raw) = extra_command_buffer {
                raw.commit();
            }
            Ok(())
        })
    }
    unsafe fn present(
        &self,
        surface: &Surface,
        texture: SurfaceTexture,
        _damage_rects: &[wgt::Rect<u32>],
    ) -> Result<(), crate::SurfaceError> {
        autoreleasepool(|_| {
            #[cfg(not(feature = "metal-rust"))]
            let _ = surface;
            #[cfg(feature = "metal-rust")]
            if available!(macos = 10.15.4, ios = 13.0, tvos = 16.0, visionos = 1.0)
                && self
                    .shared
                    .present_feedback_enabled
                    .load(atomic::Ordering::Acquire)
            {
                let count = Arc::clone(&self.shared.presented_drawables);
                let callbacks = Arc::clone(&self.shared.present_callbacks);
                let handler = block2::RcBlock::new(
                    move |drawable: NonNull<ProtocolObject<dyn MTLDrawable>>| {
                        callbacks.fetch_add(1, atomic::Ordering::AcqRel);
                        // SAFETY: Metal supplies a live drawable for the duration of the callback.
                        if unsafe { drawable.as_ref() }.presentedTime() > 0.0 {
                            count.fetch_add(1, atomic::Ordering::AcqRel);
                        }
                    },
                );
                // SAFETY: Metal copies the valid block and invokes it with a live drawable.
                unsafe {
                    texture
                        .drawable
                        .addPresentedHandler(block2::RcBlock::as_ptr(&handler));
                }
            }
            #[cfg(feature = "metal-rust")]
            {
                // wgpu-core serializes present against submit. The timeline lock
                // preserves queue ordering and the frame lock protects native identities.
                let timeline = self.shared.metal4_timeline.lock();
                if let (Some(timeline), Some(surface_frame)) =
                    (timeline.as_ref(), texture.texture.metal4_frame.as_ref())
                {
                    let frame = surface_frame.lock();
                    if frame.used {
                        let result = (|| {
                            let (drawable, residency) = frame
                                .import()
                                .ok_or(crate::SurfaceError::Device(crate::DeviceError::Lost))?;
                            // SAFETY: the retained queue belongs to this device; the mutex serializes all operations.
                            let queue =
                                metal_rust::metal4::CommandQueue::from_ffi_command_queue(unsafe {
                                    metal_rust_ffi::Metal4CommandQueue::from_mtl4_command_queue(
                                        &timeline.native_queue,
                                    )
                                });
                            let event = timeline.surface_progress.clone();
                            // SAFETY: the event is retained and created on the originating device.
                            let event = unsafe {
                                metal_rust_ffi::__private::objects::metal::SharedEvent::from_retained_mtl_shared_event(event)
                            };
                            let event =
                                metal_rust::metal::SharedEvent::from_ffi_shared_event(event);
                            // Keep the drawable, queue and progress event alive until
                            // all earlier presentation operations have left the queue.
                            let raw_device = self.shared.raw.device();
                            // SAFETY: this is the same device that created the queue.
                            let device = metal_rust::Device::from_ffi_device(unsafe {
                                metal_rust_ffi::Device::from_mtl_device(&raw_device)
                            });
                            let allocator = device.new_mtl4_command_allocator().map_err(|_| {
                                crate::SurfaceError::Device(crate::DeviceError::Lost)
                            })?;
                            let mut marker = device
                                .new_mtl4_command_buffer()
                                .and_then(|buffer| buffer.begin(&allocator, None))
                                .map_err(|_| {
                                    crate::SurfaceError::Device(crate::DeviceError::Lost)
                                })?;
                            marker.retain_drawable(&drawable);
                            marker.retain_layer_residency_set(&residency);
                            let marker = marker.end().map_err(|_| {
                                crate::SurfaceError::Device(crate::DeviceError::Lost)
                            })?;
                            let event_owner = Arc::new(Fence {
                                sync: Arc::new((wgpu_sync::CondvarMutex::new(0), Condvar::new())),
                                shared_event: Some(timeline.surface_progress.clone()),
                                failed: Arc::new(atomic::AtomicBool::new(false)),
                            });
                            queue
                                .wait_for_event(&event.as_event(), timeline.value)
                                .map_err(|_| {
                                    crate::SurfaceError::Device(crate::DeviceError::Lost)
                                })?;
                            queue.add_layer_residency_set(&residency).map_err(|_| {
                                crate::SurfaceError::Device(crate::DeviceError::Lost)
                            })?;
                            queue.signal_drawable(&drawable).map_err(|_| {
                                crate::SurfaceError::Device(crate::DeviceError::Lost)
                            })?;
                            let queue_failed = Arc::clone(&timeline.failed);
                            let presentations = Arc::clone(&surface.metal4_presentations);
                            *presentations.0.lock() += 1;
                            let callback_presentations = Arc::clone(&presentations);
                            if queue
                                .submit_with_callback(vec![marker], None, move |result| {
                                    let _keep_event_alive = &event_owner;
                                    if result.is_err() {
                                        queue_failed.store(true, atomic::Ordering::Release);
                                    }
                                    let mut count = callback_presentations.0.lock();
                                    *count -= 1;
                                    drop(count);
                                    callback_presentations.1.notify_all();
                                })
                                .is_err()
                            {
                                let mut count = presentations.0.lock();
                                *count -= 1;
                                drop(count);
                                presentations.1.notify_all();
                                return Err(crate::SurfaceError::Device(crate::DeviceError::Lost));
                            }
                            drawable.present().map_err(|_| {
                                crate::SurfaceError::Device(crate::DeviceError::Lost)
                            })?;
                            queue.remove_layer_residency_set(&residency).map_err(|_| {
                                crate::SurfaceError::Device(crate::DeviceError::Lost)
                            })?;
                            Ok(())
                        })();
                        return result;
                    }
                }
            }
            // We do not bother adjusting `command_buffer_created_not_submitted`
            // because we immediately commit this buffer.
            let command_buffer = self.shared.raw.commandBuffer().unwrap();
            command_buffer.setLabel(Some(ns_string!("(wgpu internal) Present")));

            // https://developer.apple.com/documentation/quartzcore/cametallayer/1478157-presentswithtransaction?language=objc
            if !texture.present_with_transaction {
                command_buffer.presentDrawable(&texture.drawable);
            }

            command_buffer.commit();

            if texture.present_with_transaction {
                command_buffer.waitUntilScheduled();
                texture.drawable.present();
            }
            Ok(())
        })
    }

    unsafe fn get_timestamp_period(&self) -> f32 {
        self.timestamp_period
    }

    unsafe fn wait_for_idle(&self) -> Result<(), crate::DeviceError> {
        autoreleasepool(|_| {
            #[cfg(feature = "metal-rust")]
            if let Some(timeline) = self.shared.metal4_timeline.lock().as_ref() {
                // Presentation markers are not part of wgpu's submission fence.
                // An empty marker waits for all earlier native queue operations.
                // SAFETY: the queue and device are retained and externally serialized.
                let queue = metal_rust::metal4::CommandQueue::from_ffi_command_queue(unsafe {
                    metal_rust_ffi::Metal4CommandQueue::from_mtl4_command_queue(
                        &timeline.native_queue,
                    )
                });
                let raw = self.shared.raw.device();
                // SAFETY: raw is the live device belonging to this queue.
                let device = metal_rust::Device::from_ffi_device(unsafe {
                    metal_rust_ffi::Device::from_mtl_device(&raw)
                });
                let allocator = device
                    .new_mtl4_command_allocator()
                    .map_err(|_| crate::DeviceError::Lost)?;
                let marker = device
                    .new_mtl4_command_buffer()
                    .and_then(|b| b.begin(&allocator, None))
                    .and_then(|b| b.end())
                    .map_err(|_| crate::DeviceError::Lost)?;
                queue
                    .submit(vec![marker], None)
                    .and_then(|submitted| submitted.wait())
                    .map_err(|_| crate::DeviceError::Lost)?;
            }
            let command_buffer = self
                .shared
                .raw
                .commandBuffer()
                .ok_or(crate::DeviceError::Lost)?;
            command_buffer.setLabel(Some(ns_string!("(wgpu internal) wait_for_idle")));
            #[cfg(feature = "metal-rust")]
            if let Some(timeline) = self.shared.metal4_timeline.lock().as_ref() {
                if timeline.value != 0 {
                    if let Some(event) = &timeline.fence.shared_event {
                        command_buffer.encodeWaitForEvent_value(event.as_ref(), timeline.value);
                    }
                }
            }
            command_buffer.commit();
            command_buffer.waitUntilCompleted();
            Ok(())
        })
    }
}

#[derive(Debug)]
pub struct Buffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
}

/// Owned transfers awaiting selection of a queue execution path.
#[cfg(feature = "metal-rust")]
#[derive(Debug)]
enum DeferredTransfer {
    Clear {
        buffer: Buffer,
        range: crate::MemoryRange,
    },
    Copy {
        source: Buffer,
        destination: Buffer,
        region: crate::BufferCopy,
    },
    BufferTexture {
        buffer: Buffer,
        texture: Retained<ProtocolObject<dyn MTLTexture>>,
        region: crate::BufferTextureCopy,
        extent: crate::CopyExtent,
        options: objc2_metal::MTLBlitOption,
        upload: bool,
    },
    CopyTexture {
        source: Retained<ProtocolObject<dyn MTLTexture>>,
        destination: Retained<ProtocolObject<dyn MTLTexture>>,
        region: crate::TextureCopy,
    },
}

#[cfg(feature = "metal-rust")]
impl DeferredTransfer {
    fn encode_legacy(&self, encoder: &ProtocolObject<dyn MTLBlitCommandEncoder>) {
        match self {
            Self::Clear { buffer, range } => {
                encoder.fillBuffer_range_value(&buffer.raw, conv::map_range(range), 0);
            }
            Self::Copy {
                source,
                destination,
                region,
            } => {
                // SAFETY: the HAL caller validated both buffer ranges.
                unsafe {
                    encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        &source.raw,
                        region.src_offset as usize,
                        &destination.raw,
                        region.dst_offset as usize,
                        region.size.get() as usize,
                    );
                }
            }
            Self::BufferTexture {
                buffer,
                texture,
                region,
                extent,
                options,
                upload,
            } => {
                let row = region.buffer_layout.bytes_per_row.unwrap_or(0) as usize;
                let image = if *upload && extent.depth == 1 {
                    0
                } else {
                    region
                        .buffer_layout
                        .rows_per_image
                        .map_or(0, |v| v as usize * row)
                };
                let base = &region.texture_base;
                // SAFETY: the HAL caller validated the texture and buffer copy ranges.
                unsafe {
                    if *upload {
                        encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(
                            &buffer.raw, region.buffer_layout.offset as usize, row, image,
                            conv::map_copy_extent(extent), texture, base.array_layer as usize,
                            base.mip_level as usize, conv::map_origin(&base.origin), *options,
                        );
                    } else {
                        encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(
                            texture, base.array_layer as usize, base.mip_level as usize,
                            conv::map_origin(&base.origin), conv::map_copy_extent(extent), &buffer.raw,
                            region.buffer_layout.offset as usize, row, image, *options,
                        );
                    }
                }
            }
            Self::CopyTexture {
                source,
                destination,
                region,
            } => {
                // SAFETY: the HAL caller validated these texture subresources and extent.
                unsafe {
                    encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        source,
                        region.src_base.array_layer as usize,
                        region.src_base.mip_level as usize,
                        conv::map_origin(&region.src_base.origin),
                        conv::map_copy_extent(&region.size),
                        destination,
                        region.dst_base.array_layer as usize,
                        region.dst_base.mip_level as usize,
                        conv::map_origin(&region.dst_base.origin),
                    );
                }
            }
        }
    }
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl crate::DynBuffer for Buffer {}

impl Buffer {
    fn as_raw(&self) -> NonNull<ProtocolObject<dyn MTLBuffer>> {
        unsafe { NonNull::new_unchecked(Retained::as_ptr(&self.raw) as *mut _) }
    }

    pub fn raw_handle(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }
}

#[derive(Debug)]
pub struct Texture {
    /// Should be accessed using [`Texture::raw_plane`]
    raw: Retained<ProtocolObject<dyn MTLTexture>>,
    plane1: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    format: wgt::TextureFormat,
    raw_type: MTLTextureType,
    array_layers: u32,
    mip_levels: u32,
    copy_size: crate::CopyExtent,
    #[cfg(feature = "metal-rust")]
    is_surface: bool,
    #[cfg(feature = "metal-rust")]
    metal4_frame: Option<Arc<Mutex<Metal4SurfaceFrame>>>,

    // The `drop_guard` field must be the last field of this struct so it is dropped last.
    // Do not add new fields after it.
    _drop_guard: Option<crate::DropGuard>,
}

impl Texture {
    /// Panics if called on a multi-plane texture
    pub fn raw_handle(&self) -> &ProtocolObject<dyn MTLTexture> {
        if self.plane1.is_some() {
            panic!("raw_handle called on a multi-plane texture");
        }

        &self.raw
    }

    /// Panics if called on a single-plane texture and `aspect` is [`crate::FormatAspects::PLANE_1`].
    pub fn raw_plane(
        &self,
        aspect: crate::FormatAspects,
    ) -> &Retained<ProtocolObject<dyn MTLTexture>> {
        match aspect {
            crate::FormatAspects::PLANE_1 => self
                .plane1
                .as_ref()
                .expect("plane_texture(PLANE_1) called on a single-plane texture"),
            crate::FormatAspects::PLANE_2 => {
                panic!("plane_texture(PLANE_2) called and 3-plane textures are unsupported")
            }
            _ => &self.raw,
        }
    }
}

impl crate::DynTexture for Texture {}

unsafe impl Send for Texture {}
unsafe impl Sync for Texture {}

#[derive(Debug)]
struct AttachmentInfo {
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    base_mip_level: u32,
    base_array_layer: u32,
}

#[derive(Debug)]
pub struct TextureView {
    attachment: AttachmentInfo,
    raw: Retained<ProtocolObject<dyn MTLTexture>>,
    aspects: crate::FormatAspects,
    #[cfg(feature = "metal-rust")]
    is_surface: bool,
    #[cfg(feature = "metal-rust")]
    metal4_frame: Option<Arc<Mutex<Metal4SurfaceFrame>>>,
}

impl crate::DynTextureView for TextureView {}

unsafe impl Send for TextureView {}
unsafe impl Sync for TextureView {}

impl TextureView {
    fn as_raw(&self) -> NonNull<ProtocolObject<dyn MTLTexture>> {
        unsafe { NonNull::new_unchecked(Retained::as_ptr(&self.raw) as *mut _) }
    }
}

#[derive(Debug)]
pub struct Sampler {
    raw: Retained<ProtocolObject<dyn MTLSamplerState>>,
}

impl crate::DynSampler for Sampler {}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(Sampler: Send, Sync);

impl Sampler {
    fn as_raw(&self) -> NonNull<ProtocolObject<dyn MTLSamplerState>> {
        unsafe { NonNull::new_unchecked(Retained::as_ptr(&self.raw) as *mut _) }
    }
}

#[derive(Debug)]
pub struct BindGroupLayout {
    /// Sorted list of BGL entries.
    entries: Arc<[wgt::BindGroupLayoutEntry]>,
}

impl crate::DynBindGroupLayout for BindGroupLayout {}

#[derive(Clone, Debug, Default)]
struct ResourceData<T> {
    buffers: T,
    textures: T,
    samplers: T,
}

#[derive(Clone, Debug, Default)]
struct MultiStageData<T> {
    vs: T,
    ts: T,
    ms: T,
    fs: T,
    cs: T,
}

const NAGA_STAGES: MultiStageData<naga::ShaderStage> = MultiStageData {
    vs: naga::ShaderStage::Vertex,
    ts: naga::ShaderStage::Task,
    ms: naga::ShaderStage::Mesh,
    fs: naga::ShaderStage::Fragment,
    cs: naga::ShaderStage::Compute,
};

impl<T> ops::Index<naga::ShaderStage> for MultiStageData<T> {
    type Output = T;
    fn index(&self, stage: naga::ShaderStage) -> &T {
        match stage {
            naga::ShaderStage::Vertex => &self.vs,
            naga::ShaderStage::Fragment => &self.fs,
            naga::ShaderStage::Compute => &self.cs,
            naga::ShaderStage::Task => &self.ts,
            naga::ShaderStage::Mesh => &self.ms,
            naga::ShaderStage::RayGeneration
            | naga::ShaderStage::AnyHit
            | naga::ShaderStage::ClosestHit
            | naga::ShaderStage::Miss => unimplemented!(),
        }
    }
}

impl<T> MultiStageData<T> {
    fn map_ref<Y>(&self, fun: impl Fn(&T) -> Y) -> MultiStageData<Y> {
        MultiStageData {
            vs: fun(&self.vs),
            ts: fun(&self.ts),
            ms: fun(&self.ms),
            fs: fun(&self.fs),
            cs: fun(&self.cs),
        }
    }

    fn map<Y>(self, fun: impl Fn(T) -> Y) -> MultiStageData<Y> {
        MultiStageData {
            vs: fun(self.vs),
            ts: fun(self.ts),
            ms: fun(self.ms),
            fs: fun(self.fs),
            cs: fun(self.cs),
        }
    }

    /// The iteration order here is load-bearing: `Device::create_bind_group`
    /// uses it to lay out each bind group's flat per-kind resource arrays,
    /// and `CommandEncoder::set_bind_group` uses the same order to compute
    /// each stage's base offset into those arrays.
    fn iter<'a>(&'a self) -> impl Iterator<Item = &'a T> {
        iter::once(&self.vs)
            .chain(iter::once(&self.ts))
            .chain(iter::once(&self.ms))
            .chain(iter::once(&self.fs))
            .chain(iter::once(&self.cs))
    }

    /// See [`Self::iter`].
    fn iter_mut<'a>(&'a mut self) -> impl Iterator<Item = &'a mut T> {
        iter::once(&mut self.vs)
            .chain(iter::once(&mut self.ts))
            .chain(iter::once(&mut self.ms))
            .chain(iter::once(&mut self.fs))
            .chain(iter::once(&mut self.cs))
    }
}

type MultiStageResourceCounters = MultiStageData<ResourceData<ResourceIndex>>;
type MultiStageResources = MultiStageData<naga::back::msl::EntryPointResources>;

#[derive(Debug)]
struct BindGroupLayoutInfo {
    base_resource_indices: MultiStageResourceCounters,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct ImmediateDataInfo {
    count: u32,
    buffer_index: ResourceIndex,
}

#[derive(Debug)]
pub struct PipelineLayout {
    bind_group_infos: [Option<BindGroupLayoutInfo>; crate::MAX_BIND_GROUPS],
    immediates_infos: MultiStageData<Option<ImmediateDataInfo>>,
    total_immediates: u32,
    per_stage_map: MultiStageResources,
    binding_array_length_map: FastHashMap<naga::ResourceBinding, u32>,
}

impl crate::DynPipelineLayout for PipelineLayout {}

#[derive(Debug)]
enum BufferLikeResource {
    Buffer {
        ptr: NonNull<ProtocolObject<dyn MTLBuffer>>,
        offset: wgt::BufferAddress,
        dynamic_index: Option<u32>,

        /// The buffer's size, if it is a [`Storage`] binding. Otherwise `None`.
        ///
        /// Buffers with the [`wgt::BufferBindingType::Storage`] binding type can
        /// hold WGSL runtime-sized arrays. When one does, we must pass its size to
        /// shader entry points to implement bounds checks and WGSL's `arrayLength`
        /// function. See `device::CompiledShader::sized_bindings` for details.
        ///
        /// [`Storage`]: wgt::BufferBindingType::Storage
        binding_size: Option<wgt::BufferSize>,

        binding_location: u32,
    },

    /// Bindless storage `binding_array`: one argument [`MTLBuffer`] (pointer table) plus element
    /// byte sizes `(array index, size)` for `_buffer_sizes` / runtime-sized arrays.
    ///
    /// [`MTLBuffer`]: objc2_metal::MTLBuffer
    StorageBindingArray {
        ptr: NonNull<ProtocolObject<dyn MTLBuffer>>,
        array_element_sizes: Vec<(u32, wgt::BufferSize)>,
        binding_location: u32,
    },
    AccelerationStructure(NonNull<ProtocolObject<dyn MTLAccelerationStructure>>),
}

#[derive(Debug)]
struct UseResourceInfo {
    uses: MTLResourceUsage,
    stages: MTLRenderStages,
    visible_in_compute: bool,
}

impl Default for UseResourceInfo {
    fn default() -> Self {
        Self {
            uses: MTLResourceUsage::empty(),
            stages: MTLRenderStages::empty(),
            visible_in_compute: false,
        }
    }
}

#[derive(Debug, Default)]
pub struct BindGroup {
    #[cfg(feature = "metal-rust")]
    metal4_render_writable: bool,
    #[cfg(feature = "metal-rust")]
    interop_unsupported: bool,
    #[cfg(feature = "metal-rust")]
    interop_texture_bindings: Vec<u32>,
    #[cfg(feature = "metal-rust")]
    interop_sampler_bindings: Vec<u32>,
    counters: MultiStageResourceCounters,
    buffers: Vec<BufferLikeResource>,
    samplers: Vec<NonNull<ProtocolObject<dyn MTLSamplerState>>>,
    textures: Vec<NonNull<ProtocolObject<dyn MTLTexture>>>,

    argument_buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    resources_to_use: HashMap<NonNull<ProtocolObject<dyn MTLResource>>, UseResourceInfo>,
}

/// Resources retained from a live Metal HAL bind group for native render interop.
#[cfg(feature = "metal-rust")]
pub enum MetalRustBindGroupResource {
    /// A buffer binding and its optional dynamic-offset index and size.
    Buffer {
        binding: u32,
        buffer: metal_rust::Buffer,
        offset: u64,
        dynamic_index: Option<u32>,
        size: Option<u64>,
    },
    /// A texture binding.
    Texture {
        binding: u32,
        texture: metal_rust::Texture,
    },
    /// A sampler binding.
    Sampler {
        binding: u32,
        sampler: metal_rust::metal::SamplerState,
    },
}

#[cfg(feature = "metal-rust")]
impl fmt::Debug for MetalRustBindGroupResource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer {
                binding,
                offset,
                dynamic_index,
                size,
                ..
            } => f
                .debug_struct("Buffer")
                .field("binding", binding)
                .field("offset", offset)
                .field("dynamic_index", dynamic_index)
                .field("size", size)
                .finish_non_exhaustive(),
            Self::Texture { binding, .. } => f
                .debug_struct("Texture")
                .field("binding", binding)
                .finish_non_exhaustive(),
            Self::Sampler { binding, .. } => f
                .debug_struct("Sampler")
                .field("binding", binding)
                .finish_non_exhaustive(),
        }
    }
}

#[cfg(feature = "metal-rust")]
type Metal4BufferBinding = (u32, Retained<ProtocolObject<dyn MTLBuffer>>, usize);

/// Owned compute bindings captured from a HAL bind group for Metal 4 encoding.
#[cfg(feature = "metal-rust")]
#[derive(Clone, Debug)]
pub struct Metal4ComputeBindings {
    buffers: Vec<Metal4BufferBinding>,
    textures: Vec<(u32, Retained<ProtocolObject<dyn MTLTexture>>)>,
    samplers: Vec<(u32, Retained<ProtocolObject<dyn MTLSamplerState>>)>,
    /// Shader binding sizes as (group, binding, array element, byte size).
    pub sizes: Vec<((u32, u32, u32), u64)>,
}

#[cfg(feature = "metal-rust")]
impl Metal4ComputeBindings {
    /// Applies the captured resources to a Metal-Rust argument table.
    pub fn apply(&self, table: &metal_rust::metal4::ArgumentTable) -> Result<(), String> {
        for (slot, raw, offset) in &self.buffers {
            // SAFETY: capture retained this buffer; Metal-Rust checks its device.
            let buffer = unsafe { metal_rust_ffi::Buffer::from_mtl_buffer(raw) }
                .map_err(|e| alloc::format!("{e:?}"))?;
            table
                .set_buffer(
                    &metal_rust::Buffer::from_ffi_buffer(buffer),
                    *offset,
                    *slot as usize,
                )
                .map_err(|e| alloc::format!("{e:?}"))?;
        }
        for (slot, raw) in &self.textures {
            // SAFETY: capture retained this texture; Metal-Rust checks its device.
            let texture = unsafe { metal_rust_ffi::Texture::from_mtl_texture(raw) };
            table
                .set_texture(
                    &metal_rust::Texture::from_ffi_texture(texture),
                    *slot as usize,
                )
                .map_err(|e| alloc::format!("{e:?}"))?;
        }
        for (slot, raw) in &self.samplers {
            // SAFETY: capture retained this sampler; Metal-Rust checks its device.
            let sampler = unsafe {
                metal_rust_ffi::__private::objects::metal::SamplerState::from_mtl_sampler_state(raw)
            };
            table
                .set_sampler_state(
                    &metal_rust::metal::SamplerState::from_ffi_sampler_state(sampler),
                    *slot as usize,
                )
                .map_err(|e| alloc::format!("{e:?}"))?;
        }
        Ok(())
    }
}

/// Encodes one compute dispatch using captured wgpu binding groups.
///
/// The caller must add queue ordering around the returned command buffer.
/// # Safety
/// Pipeline and bindings must belong to `device`, match the shader's layout,
/// and remain correctly synchronized with all other GPU users.
#[cfg(feature = "metal-rust")]
pub unsafe fn encode_metal4_compute_dispatch(
    device: &metal_rust::Device,
    pipeline: &metal_rust::ComputePipelineState,
    groups: &[&Metal4ComputeBindings],
    sizes: Option<(u32, &[u32])>,
    workgroups: [u32; 3],
    workgroup_size: [usize; 3],
    threadgroup_memory: &[u32],
) -> Result<metal_rust::metal4::EndedCommandBuffer, String> {
    // SAFETY: this is the single-dispatch specialization of the same contract.
    unsafe {
        encode_metal4_compute_dispatches(
            device,
            pipeline,
            groups,
            sizes,
            &[Metal4Dispatch::Direct(workgroups)],
            None,
            (workgroup_size, threadgroup_memory),
        )
    }
}

#[cfg(feature = "metal-rust")]
unsafe fn encode_metal4_compute_dispatches(
    device: &metal_rust::Device,
    pipeline: &metal_rust::ComputePipelineState,
    groups: &[&Metal4ComputeBindings],
    sizes: Option<(u32, &[u32])>,
    dispatches: &[Metal4Dispatch],
    versions: Option<&[Metal4BindingVersion]>,
    workgroup: ([usize; 3], &[u32]),
) -> Result<metal_rust::metal4::EndedCommandBuffer, String> {
    use metal_rust::metal::{ResidencyAllocation, ResidencySetDescriptor, Size, Stages};
    use metal_rust::metal4::VisibilityOptions;
    type BindingState<'a> = (
        Vec<&'a Metal4ComputeBindings>,
        Option<(u32, &'a [u32])>,
        Option<(u32, &'a [u32])>,
    );
    let (workgroup_size, threadgroup_memory) = workgroup;
    let states: Vec<BindingState<'_>> = match versions {
        Some(versions) if versions.len() == dispatches.len() => versions
            .iter()
            .map(|v| {
                (
                    v.groups.iter().collect(),
                    v.sizes
                        .as_ref()
                        .map(|(slot, words)| (*slot, words.as_slice())),
                    v.immediates
                        .as_ref()
                        .map(|(slot, words)| (*slot, words.as_slice())),
                )
            })
            .collect(),
        Some(_) => return Err("dispatch and binding snapshot counts differ".into()),
        None => vec![(groups.to_vec(), sizes, None)],
    };
    let max_slot = |slots: &mut dyn Iterator<Item = u32>| slots.max().map_or(0, |v| v as usize + 1);
    let mut descriptor = metal_rust::metal4::ArgumentTableDescriptor::new();
    let mut buffer_slots = states.iter().flat_map(|(groups, sizes, immediates)| {
        groups
            .iter()
            .flat_map(|group| group.buffers.iter().map(|v| v.0))
            .chain(sizes.map(|v| v.0))
            .chain(immediates.map(|v| v.0))
    });
    let mut texture_slots = states.iter().flat_map(|(groups, _, _)| {
        groups
            .iter()
            .flat_map(|group| group.textures.iter().map(|v| v.0))
    });
    let mut sampler_slots = states.iter().flat_map(|(groups, _, _)| {
        groups
            .iter()
            .flat_map(|group| group.samplers.iter().map(|v| v.0))
    });
    descriptor
        .set_max_buffer_bind_count(max_slot(&mut buffer_slots))
        .map_err(|e| alloc::format!("{e:?}"))?;
    descriptor
        .set_max_texture_bind_count(max_slot(&mut texture_slots))
        .map_err(|e| alloc::format!("{e:?}"))?;
    descriptor
        .set_max_sampler_state_bind_count(max_slot(&mut sampler_slots))
        .map_err(|e| alloc::format!("{e:?}"))?;
    let residency = device
        .new_residency_set(&ResidencySetDescriptor::new().map_err(|e| alloc::format!("{e:?}"))?)
        .map_err(|e| alloc::format!("{e:?}"))?;
    let mut tables = Vec::with_capacity(states.len());
    for (groups, sizes, immediates) in states {
        let table = device
            .new_mtl4_argument_table(&descriptor)
            .map_err(|e| alloc::format!("{e:?}"))?;
        for group in groups {
            group.apply(&table)?;
            for (_, raw, _) in &group.buffers {
                // SAFETY: the capture owns this buffer; caller supplies synchronization.
                let buffer = unsafe { metal_rust_ffi::Buffer::from_mtl_buffer(raw) }
                    .map_err(|e| alloc::format!("{e:?}"))?;
                residency
                    .add_allocation(ResidencyAllocation::Buffer(
                        &metal_rust::Buffer::from_ffi_buffer(buffer),
                    ))
                    .map_err(|e| alloc::format!("{e:?}"))?;
            }
            for (_, raw) in &group.textures {
                // SAFETY: the capture owns this texture; caller supplies synchronization.
                let texture = metal_rust::Texture::from_ffi_texture(unsafe {
                    metal_rust_ffi::Texture::from_mtl_texture(raw)
                });
                residency
                    .add_allocation(ResidencyAllocation::Texture(&texture))
                    .map_err(|e| alloc::format!("{e:?}"))?;
            }
        }
        if let Some((slot, words)) = sizes {
            if words.is_empty() {
                return Err("empty Metal buffer-size table".into());
            }
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
            let buffer = device
                .new_buffer(bytes.len(), metal_rust::ResourceOptions::SHARED)
                .map_err(|e| alloc::format!("{e:?}"))?;
            buffer
                .write(0, &bytes)
                .map_err(|e| alloc::format!("{e:?}"))?;
            table
                .set_buffer(&buffer, 0, slot as usize)
                .map_err(|e| alloc::format!("{e:?}"))?;
            residency
                .add_allocation(ResidencyAllocation::Buffer(&buffer))
                .map_err(|e| alloc::format!("{e:?}"))?;
        }
        if let Some((slot, words)) = immediates {
            if words.is_empty() {
                return Err("empty immediate buffer".into());
            }
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
            let buffer = device
                .new_buffer(bytes.len(), metal_rust::ResourceOptions::SHARED)
                .map_err(|e| alloc::format!("{e:?}"))?;
            buffer
                .write(0, &bytes)
                .map_err(|e| alloc::format!("{e:?}"))?;
            table
                .set_buffer(&buffer, 0, slot as usize)
                .map_err(|e| alloc::format!("{e:?}"))?;
            residency
                .add_allocation(ResidencyAllocation::Buffer(&buffer))
                .map_err(|e| alloc::format!("{e:?}"))?;
        }
        tables.push(table);
    }
    for dispatch in dispatches {
        if let Metal4Dispatch::Indirect { buffer, .. } = dispatch {
            // SAFETY: the candidate retains the indirect buffer and the caller orders its use.
            let buffer = unsafe { metal_rust_ffi::Buffer::from_mtl_buffer(buffer) }
                .map_err(|e| alloc::format!("{e:?}"))?;
            residency
                .add_allocation(ResidencyAllocation::Buffer(
                    &metal_rust::Buffer::from_ffi_buffer(buffer),
                ))
                .map_err(|e| alloc::format!("{e:?}"))?;
        }
    }
    residency.commit().map_err(|e| alloc::format!("{e:?}"))?;
    let allocator = device
        .new_mtl4_command_allocator()
        .map_err(|e| alloc::format!("{e:?}"))?;
    let mut command = device
        .new_mtl4_command_buffer()
        .map_err(|e| alloc::format!("{e:?}"))?
        .begin(&allocator, None)
        .map_err(|e| alloc::format!("{e:?}"))?;
    command
        .use_residency_set(&residency)
        .map_err(|e| alloc::format!("{e:?}"))?;
    let encoder = command
        .compute_encoder()
        .map_err(|e| alloc::format!("{e:?}"))?;
    for (index, workgroups) in dispatches.iter().enumerate() {
        if index != 0 {
            encoder
                .barrier_after_encoder_stages(
                    Stages::StageDispatch,
                    Stages::StageDispatch,
                    VisibilityOptions::VisibilityOptionDevice,
                )
                .map_err(|e| alloc::format!("{e:?}"))?;
        }
        let version = versions.map(|versions| &versions[index]);
        let version_pipeline = if let Some(version) = version {
            // SAFETY: callers provide retained pipeline objects from the same device.
            let state = unsafe {
                metal_rust_ffi::ComputePipelineState::from_mtl_compute_pipeline_state(
                    &version.pipeline,
                )
            };
            Some(metal_rust::ComputePipelineState::from_ffi_compute_pipeline_state(state))
        } else {
            None
        };
        encoder
            .set_compute_pipeline_state(version_pipeline.as_ref().unwrap_or(pipeline))
            .map_err(|e| alloc::format!("{e:?}"))?;
        let (workgroup_size, threadgroup_memory) = version
            .map_or((workgroup_size, threadgroup_memory), |v| {
                (v.workgroup_size, v.threadgroup_memory.as_slice())
            });
        for (memory_index, length) in threadgroup_memory.iter().enumerate() {
            let aligned = length
                .checked_add(15)
                .ok_or("threadgroup memory size overflow")?
                & !15;
            encoder
                .set_threadgroup_memory_length(aligned as usize, memory_index)
                .map_err(|e| alloc::format!("{e:?}"))?;
        }
        let table = if tables.len() == 1 {
            &tables[0]
        } else {
            &tables[index]
        };
        encoder
            .set_argument_table(Some(table))
            .map_err(|e| alloc::format!("{e:?}"))?;
        let threads = Size::new(workgroup_size[0], workgroup_size[1], workgroup_size[2]);
        match workgroups {
            Metal4Dispatch::Direct(count) => encoder.dispatch_threadgroups(
                Size::new(count[0] as usize, count[1] as usize, count[2] as usize),
                threads,
            ),
            Metal4Dispatch::Indirect { buffer, offset } => {
                // SAFETY: the candidate retains the indirect buffer and the caller orders its use.
                let buffer = unsafe { metal_rust_ffi::Buffer::from_mtl_buffer(buffer) }
                    .map_err(|e| alloc::format!("{e:?}"))?;
                encoder.dispatch_threadgroups_indirect(
                    &metal_rust::Buffer::from_ffi_buffer(buffer),
                    *offset,
                    threads,
                )
            }
        }
        .map_err(|e| alloc::format!("{e:?}"))?;
    }
    encoder.end().map_err(|e| alloc::format!("{e:?}"))?;
    command.end().map_err(|e| alloc::format!("{e:?}"))
}

impl BindGroup {
    /// Captures compute-stage slots, dynamic offsets and resource owners.
    ///
    /// Returns `None` for unsupported indirect resources or invalid metadata.
    /// # Safety
    /// The caller must supply the pipeline layout and dynamic offsets used for
    /// this bind group, keep the originating HAL owners live during capture,
    /// and synchronize native GPU use with every other resource owner.
    #[cfg(feature = "metal-rust")]
    pub unsafe fn capture_metal4_compute_bindings(
        &self,
        layout: &PipelineLayout,
        group_index: u32,
        dynamic_offsets: &[wgt::DynamicOffset],
    ) -> Option<Metal4ComputeBindings> {
        let info = layout
            .bind_group_infos
            .get(group_index as usize)?
            .as_ref()?;
        if self.resources_to_use.values().any(|r| r.visible_in_compute) {
            return None;
        }
        let base = |f: fn(&ResourceData<u32>) -> u32| {
            f(&self.counters.vs)
                + f(&self.counters.ts)
                + f(&self.counters.ms)
                + f(&self.counters.fs)
        };
        let mut result = Metal4ComputeBindings {
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            sizes: Vec::new(),
        };
        let start = base(|r| r.buffers) as usize;
        for i in 0..self.counters.cs.buffers as usize {
            let (ptr, offset) = match self.buffers.get(start + i)? {
                BufferLikeResource::Buffer {
                    ptr,
                    offset,
                    dynamic_index,
                    binding_size,
                    binding_location,
                } => {
                    let dynamic = match dynamic_index {
                        Some(index) => *dynamic_offsets.get(*index as usize)? as u64,
                        None => 0,
                    };
                    let offset = offset.checked_add(dynamic)?;
                    if let Some(size) = binding_size {
                        result
                            .sizes
                            .push(((group_index, *binding_location, 0), size.get()));
                    }
                    (*ptr, usize::try_from(offset).ok()?)
                }
                BufferLikeResource::StorageBindingArray {
                    ptr,
                    array_element_sizes,
                    binding_location,
                } => {
                    for &(element, size) in array_element_sizes {
                        result
                            .sizes
                            .push(((group_index, *binding_location, element), size.get()));
                    }
                    (*ptr, 0)
                }
                BufferLikeResource::AccelerationStructure(_) => return None,
            };
            // SAFETY: caller keeps the originating bind-group resources alive during capture.
            let raw = unsafe { ptr.as_ref() }.retain();
            if offset > raw.length() {
                return None;
            }
            result.buffers.push((
                info.base_resource_indices
                    .cs
                    .buffers
                    .checked_add(i as u32)?,
                raw,
                offset,
            ));
        }
        let start = base(|r| r.textures) as usize;
        for i in 0..self.counters.cs.textures as usize {
            // SAFETY: caller keeps the originating bind-group resources alive during capture.
            let raw = unsafe { self.textures.get(start + i)?.as_ref() }.retain();
            result.textures.push((
                info.base_resource_indices
                    .cs
                    .textures
                    .checked_add(i as u32)?,
                raw,
            ));
        }
        let start = base(|r| r.samplers) as usize;
        for i in 0..self.counters.cs.samplers as usize {
            // SAFETY: caller keeps the originating bind-group resources alive during capture.
            let raw = unsafe { self.samplers.get(start + i)?.as_ref() }.retain();
            result.samplers.push((
                info.base_resource_indices
                    .cs
                    .samplers
                    .checked_add(i as u32)?,
                raw,
            ));
        }
        Some(result)
    }
    #[cfg(feature = "metal-rust")]
    unsafe fn capture_metal4_render_bindings(
        &self,
        layout: &PipelineLayout,
        group_index: u32,
        dynamic_offsets: &[wgt::DynamicOffset],
        stage: naga::ShaderStage,
    ) -> Option<Metal4ComputeBindings> {
        let info = layout
            .bind_group_infos
            .get(group_index as usize)?
            .as_ref()?;
        if self.metal4_render_writable || !self.resources_to_use.is_empty() {
            return None;
        }
        let (base_stage, counts, indices) = match stage {
            naga::ShaderStage::Vertex => (
                ResourceData::default(),
                &self.counters.vs,
                &info.base_resource_indices.vs,
            ),
            naga::ShaderStage::Fragment => (
                ResourceData {
                    buffers: self.counters.vs.buffers
                        + self.counters.ts.buffers
                        + self.counters.ms.buffers,
                    textures: self.counters.vs.textures
                        + self.counters.ts.textures
                        + self.counters.ms.textures,
                    samplers: self.counters.vs.samplers
                        + self.counters.ts.samplers
                        + self.counters.ms.samplers,
                },
                &self.counters.fs,
                &info.base_resource_indices.fs,
            ),
            _ => return None,
        };
        let mut result = Metal4ComputeBindings {
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            sizes: Vec::new(),
        };
        let start = base_stage.buffers as usize;
        for i in 0..counts.buffers as usize {
            let (ptr, offset) = match self.buffers.get(start + i)? {
                BufferLikeResource::Buffer {
                    ptr,
                    offset,
                    dynamic_index,
                    binding_size,
                    binding_location,
                } => {
                    let dynamic = match dynamic_index {
                        Some(index) => *dynamic_offsets.get(*index as usize)? as u64,
                        None => 0,
                    };
                    let offset = offset.checked_add(dynamic)?;
                    if let Some(size) = binding_size {
                        result
                            .sizes
                            .push(((group_index, *binding_location, 0), size.get()));
                    }
                    (*ptr, usize::try_from(offset).ok()?)
                }
                BufferLikeResource::StorageBindingArray {
                    ptr,
                    array_element_sizes,
                    binding_location,
                } => {
                    for &(element, size) in array_element_sizes {
                        result
                            .sizes
                            .push(((group_index, *binding_location, element), size.get()));
                    }
                    (*ptr, 0)
                }
                BufferLikeResource::AccelerationStructure(_) => return None,
            };
            // SAFETY: caller keeps the originating bind-group resources alive during capture.
            let raw = unsafe { ptr.as_ref() }.retain();
            if offset > raw.length() {
                return None;
            }
            result
                .buffers
                .push((indices.buffers.checked_add(i as u32)?, raw, offset));
        }
        let start = base_stage.textures as usize;
        for i in 0..counts.textures as usize {
            // SAFETY: caller keeps the originating bind-group resources alive during capture.
            let raw = unsafe { self.textures.get(start + i)?.as_ref() }.retain();
            result
                .textures
                .push((indices.textures.checked_add(i as u32)?, raw));
        }
        let start = base_stage.samplers as usize;
        for i in 0..counts.samplers as usize {
            // SAFETY: caller keeps the originating bind-group resources alive during capture.
            let raw = unsafe { self.samplers.get(start + i)?.as_ref() }.retain();
            result
                .samplers
                .push((indices.samplers.checked_add(i as u32)?, raw));
        }
        Some(result)
    }
}

impl crate::DynBindGroup for BindGroup {}

unsafe impl Send for BindGroup {}
unsafe impl Sync for BindGroup {}

#[derive(Debug)]
pub enum ShaderModuleSource {
    Naga(crate::NagaShader),
    Passthrough(PassthroughShader),
}

#[derive(Debug)]
pub struct PassthroughShader {
    pub library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pub num_workgroups: HashMap<String, (u32, u32, u32)>,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(PassthroughShader: Send, Sync);

#[derive(Debug)]
pub struct ShaderModule {
    source: ShaderModuleSource,
    runtime_checks: wgt::ShaderRuntimeChecks,
}

impl crate::DynShaderModule for ShaderModule {}

#[derive(Debug)]
struct PipelineStageInfo {
    #[allow(dead_code)]
    library: Option<Retained<ProtocolObject<dyn MTLLibrary>>>,
    immediates: Option<ImmediateDataInfo>,

    /// The buffer argument table index at which we pass runtime-sized arrays' buffer sizes.
    ///
    /// See `device::CompiledShader::sized_bindings` for more details.
    sizes_slot: Option<naga::back::msl::Slot>,

    /// Bindings of all WGSL `storage` globals that contain runtime-sized arrays.
    ///
    /// See `device::CompiledShader::sized_bindings` for more details.
    sized_bindings: Vec<(naga::ResourceBinding, u32)>,

    /// Info on all bound vertex buffers, shared with the pipeline.
    vertex_buffer_mappings: Arc<[naga::back::msl::VertexBufferMapping]>,

    /// The workgroup size for compute, task or mesh stages
    raw_wg_size: MTLSize,

    /// The workgroup memory sizes for compute task or mesh stages
    work_group_memory_sizes: Vec<u32>,
}

// TODO(madsmtm): Derive this when a release with
// https://github.com/madsmtm/objc2/issues/804 is available (likely 0.4).
impl Default for PipelineStageInfo {
    fn default() -> Self {
        Self {
            library: Default::default(),
            immediates: Default::default(),
            sizes_slot: Default::default(),
            sized_bindings: Default::default(),
            vertex_buffer_mappings: Default::default(),
            raw_wg_size: MTLSize {
                width: 0,
                height: 0,
                depth: 0,
            },
            work_group_memory_sizes: Default::default(),
        }
    }
}

impl PipelineStageInfo {
    fn clear(&mut self) {
        self.immediates = None;
        self.sizes_slot = None;
        self.sized_bindings.clear();
        self.vertex_buffer_mappings = Default::default();
        self.library = None;
        self.work_group_memory_sizes.clear();
        self.raw_wg_size = MTLSize {
            width: 0,
            height: 0,
            depth: 0,
        };
    }

    fn assign_from(&mut self, other: &Self) {
        self.immediates = other.immediates;
        self.sizes_slot = other.sizes_slot;
        self.sized_bindings.clear();
        self.sized_bindings.extend_from_slice(&other.sized_bindings);
        self.vertex_buffer_mappings = Arc::clone(&other.vertex_buffer_mappings);
        self.library = Some(other.library.as_ref().unwrap().clone());
        self.raw_wg_size = other.raw_wg_size;
        self.work_group_memory_sizes.clear();
        self.work_group_memory_sizes
            .extend_from_slice(&other.work_group_memory_sizes);
    }
}

#[derive(Debug)]
pub struct RenderPipeline {
    raw: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// ICB-capable variant of `raw`, used only to execute multi-draws lowered
    /// to ICBs; `None` when the device doesn't lower multi-draws or Metal
    /// rejects the variant.
    icb_raw: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    vs_info: Option<PipelineStageInfo>,
    fs_info: Option<PipelineStageInfo>,
    ts_info: Option<PipelineStageInfo>,
    ms_info: Option<PipelineStageInfo>,
    #[cfg(feature = "metal-rust")]
    interop_vertex_bindings: naga::back::msl::BindingMap,
    #[cfg(feature = "metal-rust")]
    interop_fragment_bindings: naga::back::msl::BindingMap,
    raw_primitive_type: MTLPrimitiveType,
    raw_triangle_fill_mode: MTLTriangleFillMode,
    raw_front_winding: MTLWinding,
    raw_cull_mode: MTLCullMode,
    raw_depth_clip_mode: Option<MTLDepthClipMode>,
    depth_stencil: Option<(
        Retained<ProtocolObject<dyn MTLDepthStencilState>>,
        wgt::DepthBiasState,
    )>,
}

/// Dynamic state paired with an imported Metal render pipeline.
#[cfg(feature = "metal-rust")]
pub struct MetalRustRenderState {
    pub cull_mode: metal_rust::metal::CullMode,
    pub front_winding: metal_rust::metal::Winding,
    pub fill_mode: metal_rust::metal::TriangleFillMode,
    pub depth_clip: Option<metal_rust::metal::DepthClipMode>,
    pub depth_stencil: Option<metal_rust::metal::DepthStencilState>,
    pub depth_bias: Option<(f32, f32, f32)>,
}

#[cfg(feature = "metal-rust")]
impl fmt::Debug for MetalRustRenderState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalRustRenderState")
            .field("cull_mode", &self.cull_mode)
            .field("front_winding", &self.front_winding)
            .field("fill_mode", &self.fill_mode)
            .field("depth_clip", &self.depth_clip)
            .field("depth_bias", &self.depth_bias)
            .finish_non_exhaustive()
    }
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(RenderPipeline: Send, Sync);

impl crate::DynRenderPipeline for RenderPipeline {}

/// Metal size-table slot, WGSL storage bindings and native vertex slots.
#[cfg(feature = "metal-rust")]
pub type RenderBufferSizes = (u32, Vec<(u32, u32, u32)>, Vec<u32>);

#[cfg(feature = "metal-rust")]
impl RenderPipeline {
    /// Returns the packed render-resource buffer slot, when used by the shader backend.
    pub fn interop_resource_buffer_slot(&self, _stage: naga::ShaderStage) -> Option<u32> {
        // The wgpu 31 MSL backend binds these resources individually.
        None
    }

    /// Returns the Metal buffer slot corresponding to a wgpu vertex-buffer slot.
    pub fn interop_vertex_buffer_slot(&self, slot: u32) -> Option<u32> {
        let metal_slot = adapter::MAX_BUFFERS.checked_sub(1)?.checked_sub(slot)?;
        self.vs_info
            .as_ref()?
            .vertex_buffer_mappings
            .iter()
            .any(|mapping| mapping.id == metal_slot)
            .then_some(metal_slot)
    }

    /// Returns the shader size-table slot, storage bindings and vertex slots in order.
    pub fn interop_sizes(&self, stage: naga::ShaderStage) -> Option<RenderBufferSizes> {
        let info = match stage {
            naga::ShaderStage::Vertex => self.vs_info.as_ref()?,
            naga::ShaderStage::Fragment => self.fs_info.as_ref()?,
            _ => return None,
        };
        Some((
            u32::from(info.sizes_slot?),
            info.sized_bindings
                .iter()
                .map(|(b, i)| (b.group, b.binding, *i))
                .collect(),
            info.vertex_buffer_mappings.iter().map(|m| m.id).collect(),
        ))
    }

    /// Returns the native resource binding assigned by the pipeline layout.
    pub fn interop_binding(
        &self,
        stage: naga::ShaderStage,
        group: u32,
        binding: u32,
    ) -> Option<&naga::back::msl::BindTarget> {
        let map = match stage {
            naga::ShaderStage::Vertex => &self.interop_vertex_bindings,
            naga::ShaderStage::Fragment => &self.interop_fragment_bindings,
            _ => return None,
        };
        map.get(&naga::ResourceBinding { group, binding })
    }
}

#[derive(Debug)]
pub struct ComputePipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    cs_info: PipelineStageInfo,
    #[cfg(feature = "metal-rust")]
    interop_bindings: naga::back::msl::BindingMap,
}

/// Metal buffer size table slot and ordered WGSL group, binding and element indices.
#[cfg(feature = "metal-rust")]
pub type ComputeBufferSizes = (u32, Vec<(u32, u32, u32)>);

#[cfg(feature = "metal-rust")]
impl ComputePipeline {
    /// Returns the native resource binding assigned by the pipeline layout.
    pub fn interop_binding(
        &self,
        group: u32,
        binding: u32,
    ) -> Option<&naga::back::msl::BindTarget> {
        self.interop_bindings
            .get(&naga::ResourceBinding { group, binding })
    }

    /// Returns the native buffer slot assigned to a WGSL binding.
    pub fn interop_buffer_slot(&self, group: u32, binding: u32) -> Option<u32> {
        self.interop_bindings
            .get(&naga::ResourceBinding { group, binding })?
            .buffer
            .map(u32::from)
    }
    /// Returns the generated buffer-size slot and its binding order.
    pub fn interop_buffer_sizes(&self) -> Option<ComputeBufferSizes> {
        Some((
            u32::from(self.cs_info.sizes_slot?),
            self.cs_info
                .sized_bindings
                .iter()
                .map(|(b, i)| (b.group, b.binding, *i))
                .collect(),
        ))
    }
    /// Builds the Metal buffer-size table in the order expected by Naga's
    /// compiled shader. Missing bindings use zero; sizes larger than `u32`
    /// saturate, matching the regular Metal encoder's bounds-check table.
    pub fn interop_build_buffer_sizes(
        &self,
        sizes: &[((u32, u32, u32), u64)],
    ) -> Option<(u32, Vec<u32>)> {
        let (slot, bindings) = self.interop_buffer_sizes()?;
        if bindings.is_empty() {
            return None;
        }
        let words = bindings
            .iter()
            .map(|binding| {
                sizes
                    .iter()
                    .find(|(key, _)| key == binding)
                    .map(|(_, size)| u32::try_from(*size).unwrap_or(u32::MAX))
                    .unwrap_or_default()
            })
            .collect();
        Some((slot, words))
    }

    /// Returns the compiled workgroup dimensions.
    pub fn interop_workgroup_size(&self) -> [usize; 3] {
        let size = self.cs_info.raw_wg_size;
        [size.width, size.height, size.depth]
    }
    /// Returns the compiled threadgroup memory allocations.
    pub fn interop_threadgroup_memory_sizes(&self) -> &[u32] {
        &self.cs_info.work_group_memory_sizes
    }
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(ComputePipeline: Send, Sync);

impl crate::ComputePipeline for ComputePipeline {
    fn get_subgroup_size(&self) -> Option<u32> {
        self.raw.threadExecutionWidth().try_into().ok()
    }
}

#[derive(Debug)]
pub struct RayTracingPipeline {}

impl crate::DynRayTracingPipeline for RayTracingPipeline {}

#[derive(Debug, Clone)]
pub struct QuerySet {
    raw_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    //Metal has a custom buffer for counters.
    counter_sample_buffer: Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    ty: wgt::QueryType,
}

impl crate::DynQuerySet for QuerySet {}

unsafe impl Send for QuerySet {}
unsafe impl Sync for QuerySet {}

#[derive(Debug)]
pub struct Fence {
    sync: Arc<(wgpu_sync::CondvarMutex<crate::FenceValue>, Condvar)>,
    shared_event: Option<Retained<ProtocolObject<dyn MTLSharedEvent>>>,
    #[cfg(feature = "metal-rust")]
    failed: Arc<atomic::AtomicBool>,
}

impl crate::DynFence for Fence {}

unsafe impl Send for Fence {}
unsafe impl Sync for Fence {}

impl Fence {
    fn get_latest(&self) -> crate::FenceValue {
        *self.sync.0.lock()
    }

    /// Retains the exact native completion event for an external Metal queue.
    #[cfg(feature = "metal-rust")]
    pub fn retained_shared_event(&self) -> Option<Retained<ProtocolObject<dyn MTLSharedEvent>>> {
        self.shared_event.clone()
    }

    /// Retains this fence's shared event as a Metal-Rust owner.
    #[cfg(feature = "metal-rust")]
    pub fn metal_rust_shared_event(&self) -> Option<metal_rust::metal::SharedEvent> {
        let event = self.shared_event.clone()?;
        // SAFETY: the fence owns a retained MTLSharedEvent on this device.
        let imported = unsafe {
            metal_rust_ffi::__private::objects::metal::SharedEvent::from_retained_mtl_shared_event(
                event,
            )
        };
        Some(metal_rust::metal::SharedEvent::from_ffi_shared_event(
            imported,
        ))
    }

    pub fn raw_shared_event(&self) -> Option<&ProtocolObject<dyn MTLSharedEvent>> {
        self.shared_event.as_deref()
    }
}

struct IndexState {
    buffer_ptr: NonNull<ProtocolObject<dyn MTLBuffer>>,
    offset: wgt::BufferAddress,
    stride: wgt::BufferAddress,
    raw_type: MTLIndexType,
}

#[derive(Default)]
struct Temp {
    binding_sizes: Vec<u32>,
    icb_argument_encoders: icb::IcbArgumentEncoderCache,
}

// Any state in this struct that may be dirty after an abandoned encoding must
// be reset in `discard_encoding` for possible encoder reuse.
struct CommandState {
    blit: Option<Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>>,
    acceleration_structure_builder:
        Option<Retained<ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>>>,
    render: Option<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>>,
    compute: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    render_pipeline: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    render_pipeline_icb: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    raw_primitive_type: MTLPrimitiveType,
    index: Option<IndexState>,
    stage_infos: MultiStageData<PipelineStageInfo>,

    /// Sizes of currently bound [`wgt::BufferBindingType::Storage`] buffers.
    ///
    /// Specifically:
    ///
    /// - The keys are [`ResourceBinding`] values (that is, the WGSL `@group`
    ///   and `@binding` attributes) for `var<storage>` global variables in the
    ///   current module that contain runtime-sized arrays.
    ///
    /// - The values are the actual sizes of the buffers currently bound to
    ///   provide those globals' contents, which are needed to implement bounds
    ///   checks and the WGSL `arrayLength` function.
    ///
    /// For each stage `S` in `stage_infos`, we consult this to find the sizes
    /// of the buffers listed in `stage_infos.S.sized_bindings`, which we must
    /// pass to the entry point.
    ///
    /// See `device::CompiledShader::sized_bindings` for more details.
    ///
    /// [`ResourceBinding`]: naga::ResourceBinding
    storage_buffer_length_map: FastHashMap<(naga::ResourceBinding, u32), wgt::BufferSize>,

    /// Sizes of currently bound vertex buffers.
    ///
    /// Unlike storage buffer bindings, these may have size zero.
    vertex_buffer_size_map: FastHashMap<u32, wgt::BufferAddress>,

    immediates: Vec<u32>,

    /// Timer query that should be executed when the next pass starts.
    pending_timer_queries: Vec<(QuerySet, u32)>,
}

#[cfg(feature = "metal-rust")]
type RenderVertexBuffer = (Retained<ProtocolObject<dyn MTLBuffer>>, usize, u64);

#[cfg(feature = "metal-rust")]
type RenderVertexBinding = (u32, Retained<ProtocolObject<dyn MTLBuffer>>, usize, u64);

#[cfg(feature = "metal-rust")]
#[derive(Clone, Debug)]
struct RenderIndexBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: u64,
    size: u64,
    format: wgt::IndexFormat,
}

#[cfg(feature = "metal-rust")]
#[derive(Debug)]
enum RenderDrawCall {
    Direct {
        first: u32,
        count: u32,
    },
    Indexed {
        binding: RenderIndexBuffer,
        first: u32,
        count: u32,
        base_vertex: i32,
    },
    Indirect {
        arguments: Retained<ProtocolObject<dyn MTLBuffer>>,
        offset: usize,
    },
    IndexedIndirect {
        binding: RenderIndexBuffer,
        arguments: Retained<ProtocolObject<dyn MTLBuffer>>,
        offset: usize,
    },
}

#[cfg(feature = "metal-rust")]
#[derive(Debug)]
struct RenderColorAttachment {
    index: usize,
    is_surface: bool,
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    level: u32,
    slice: u32,
    resolve: Option<(Retained<ProtocolObject<dyn MTLTexture>>, bool)>,
    store: bool,
    clear: Option<wgt::Color>,
}

#[cfg(feature = "metal-rust")]
#[derive(Debug)]
struct RenderDepthAttachment {
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    level: u32,
    slice: u32,
    clear: Option<f64>,
}

#[cfg(feature = "metal-rust")]
#[derive(Debug)]
struct RenderStencilAttachment {
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    level: u32,
    slice: u32,
    clear: Option<u32>,
}

#[cfg(feature = "metal-rust")]
#[derive(Clone, Debug, Default)]
struct RenderStageSizes {
    slot: Option<u32>,
    bindings: Vec<(naga::ResourceBinding, u32)>,
}

#[cfg(feature = "metal-rust")]
#[derive(Debug)]
struct RenderDraw {
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    primitive: MTLPrimitiveType,
    cull: MTLCullMode,
    winding: MTLWinding,
    fill: MTLTriangleFillMode,
    depth_stencil: Option<(
        Retained<ProtocolObject<dyn MTLDepthStencilState>>,
        wgt::DepthBiasState,
    )>,
    viewport: Option<objc2_metal::MTLViewport>,
    scissor: Option<objc2_metal::MTLScissorRect>,
    blend_color: Option<[f32; 4]>,
    stencil_reference: u32,
    call: RenderDrawCall,
    // Only subsequent draws in one multi-draw call share an unchanged state.
    reuse_previous_state: bool,
    first_instance: u32,
    instance_count: u32,
    vertex_buffers: Vec<RenderVertexBinding>,
    vertex_sizes: RenderStageSizes,
    fragment_sizes: RenderStageSizes,
    groups: Vec<(Metal4ComputeBindings, Metal4ComputeBindings)>,
}

#[cfg(feature = "metal-rust")]
type RenderPipelineSnapshot = (
    Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    MTLPrimitiveType,
    MTLCullMode,
    MTLWinding,
    MTLTriangleFillMode,
    Option<(
        Retained<ProtocolObject<dyn MTLDepthStencilState>>,
        wgt::DepthBiasState,
    )>,
);

#[cfg(feature = "metal-rust")]
#[derive(Debug)]
struct RenderCandidate {
    active: bool,
    colors: Vec<RenderColorAttachment>,
    surface: Option<Arc<Mutex<Metal4SurfaceFrame>>>,
    depth: Option<RenderDepthAttachment>,
    stencil: Option<RenderStencilAttachment>,
    current_pipeline: Option<RenderPipelineSnapshot>,
    vertex_mappings: Vec<u32>,
    vertex_sizes: RenderStageSizes,
    fragment_sizes: RenderStageSizes,
    vertex_buffers: FastHashMap<u32, RenderVertexBuffer>,
    index_buffer: Option<RenderIndexBuffer>,
    groups: Vec<Option<(Metal4ComputeBindings, Metal4ComputeBindings)>>,
    group_order: Vec<usize>,
    viewport: Option<objc2_metal::MTLViewport>,
    scissor: Option<objc2_metal::MTLScissorRect>,
    blend_color: Option<[f32; 4]>,
    stencil_reference: u32,
    draws: Vec<RenderDraw>,
}

#[cfg(feature = "metal-rust")]
impl RenderCandidate {
    fn record_draw(
        &mut self,
        call: RenderDrawCall,
        first_instance: u32,
        instance_count: u32,
        reuse_previous_state: bool,
    ) -> Option<()> {
        let (pipeline, primitive, cull, winding, fill, depth_stencil) =
            self.current_pipeline.as_ref()?;
        let vertex_buffers = self
            .vertex_mappings
            .iter()
            .map(|slot| {
                self.vertex_buffers
                    .get(slot)
                    .map(|(buffer, offset, size)| (*slot, buffer.clone(), *offset, *size))
            })
            .collect::<Option<Vec<_>>>()?;
        self.draws.push(RenderDraw {
            pipeline: pipeline.clone(),
            primitive: *primitive,
            cull: *cull,
            winding: *winding,
            fill: *fill,
            depth_stencil: depth_stencil.clone(),
            viewport: self.viewport,
            scissor: self.scissor,
            blend_color: self.blend_color,
            stencil_reference: self.stencil_reference,
            call,
            reuse_previous_state,
            first_instance,
            instance_count,
            vertex_buffers,
            vertex_sizes: self.vertex_sizes.clone(),
            fragment_sizes: self.fragment_sizes.clone(),
            groups: self
                .group_order
                .iter()
                .filter_map(|&i| self.groups[i].clone())
                .collect(),
        });
        Some(())
    }
    unsafe fn encode(
        &self,
        raw_device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<metal_rust::metal4::EndedCommandBuffer, String> {
        use metal_rust::metal::{ClearColor, ResidencyAllocation, ResidencySetDescriptor};
        // SAFETY: queue and candidates retain the native device and enforce GPU ordering.
        let device = metal_rust::Device::from_ffi_device(unsafe {
            metal_rust_ffi::Device::from_mtl_device(raw_device)
        });
        let residency = device
            .new_residency_set(&ResidencySetDescriptor::new().map_err(|e| alloc::format!("{e:?}"))?)
            .map_err(|e| alloc::format!("{e:?}"))?;
        let mut textures = Vec::with_capacity(self.colors.len());
        let mut resolves = Vec::with_capacity(self.colors.len());
        for color in &self.colors {
            if !core::ptr::eq(&*color.texture.device(), raw_device) {
                return Err("render target belongs to another device".into());
            }
            // SAFETY: the candidate retains the native texture and the queue orders access.
            let texture = metal_rust::Texture::from_ffi_texture(unsafe {
                metal_rust_ffi::Texture::from_mtl_texture(&color.texture)
            });
            if !color.is_surface {
                residency
                    .add_allocation(ResidencyAllocation::Texture(&texture))
                    .map_err(|e| alloc::format!("{e:?}"))?;
            }
            textures.push(texture);
            let resolve = if let Some((raw, is_surface)) = &color.resolve {
                if !core::ptr::eq(&*raw.device(), raw_device) {
                    return Err("resolve target belongs to another device".into());
                }
                // SAFETY: the candidate retains the texture and the queue orders access.
                let texture = metal_rust::Texture::from_ffi_texture(unsafe {
                    metal_rust_ffi::Texture::from_mtl_texture(raw)
                });
                if !is_surface {
                    residency
                        .add_allocation(ResidencyAllocation::Texture(&texture))
                        .map_err(|e| alloc::format!("{e:?}"))?;
                }
                Some(texture)
            } else {
                None
            };
            resolves.push(resolve);
        }
        let depth_texture = if let Some(depth) = &self.depth {
            if !core::ptr::eq(&*depth.texture.device(), raw_device) {
                return Err("depth texture belongs to another device".into());
            }
            // SAFETY: the candidate retains the native texture and the queue orders access.
            let texture = metal_rust::Texture::from_ffi_texture(unsafe {
                metal_rust_ffi::Texture::from_mtl_texture(&depth.texture)
            });
            residency
                .add_allocation(ResidencyAllocation::Texture(&texture))
                .map_err(|e| alloc::format!("{e:?}"))?;
            Some(texture)
        } else {
            None
        };
        let stencil_texture = if let Some(stencil) = &self.stencil {
            if !core::ptr::eq(&*stencil.texture.device(), raw_device) {
                return Err("stencil texture belongs to another device".into());
            }
            // SAFETY: the candidate retains the texture and the queue orders access.
            let texture = metal_rust::Texture::from_ffi_texture(unsafe {
                metal_rust_ffi::Texture::from_mtl_texture(&stencil.texture)
            });
            residency
                .add_allocation(ResidencyAllocation::Texture(&texture))
                .map_err(|e| alloc::format!("{e:?}"))?;
            Some(texture)
        } else {
            None
        };
        let mut tables: Vec<(
            Option<metal_rust::metal4::ArgumentTable>,
            Option<metal_rust::metal4::ArgumentTable>,
        )> = Vec::with_capacity(self.draws.len());
        for draw in &self.draws {
            if draw.reuse_previous_state {
                let previous = tables.last().ok_or("missing previous draw tables")?;
                tables.push(previous.clone());
                continue;
            }
            let vertex_groups: Vec<_> = draw.groups.iter().map(|(vs, _)| vs).collect();
            let fragment_groups: Vec<_> = draw.groups.iter().map(|(_, fs)| fs).collect();
            let vertex = encode_metal4_render_table(
                &device,
                &residency,
                &vertex_groups,
                &draw.vertex_buffers,
                &draw.vertex_sizes,
                raw_device,
            )?;
            let fragment = encode_metal4_render_table(
                &device,
                &residency,
                &fragment_groups,
                &[],
                &draw.fragment_sizes,
                raw_device,
            )?;
            tables.push((vertex, fragment));
        }
        let mut index_buffers = Vec::with_capacity(self.draws.len());
        let mut argument_buffers = Vec::with_capacity(self.draws.len());
        let mut retained_buffers: FastHashMap<
            *const ProtocolObject<dyn MTLBuffer>,
            metal_rust::Buffer,
        > = FastHashMap::default();
        let mut import_draw_buffer = |raw: &Retained<ProtocolObject<dyn MTLBuffer>>| {
            let key = Retained::as_ptr(raw);
            if let Some(buffer) = retained_buffers.get(&key) {
                return Ok::<_, String>(buffer.clone());
            }
            if !core::ptr::eq(&*raw.device(), raw_device) {
                return Err("draw buffer belongs to another device".into());
            }
            // SAFETY: the draw retains the buffer and the queue orders its GPU use.
            let buffer = unsafe { metal_rust_ffi::Buffer::from_mtl_buffer(raw) }
                .map_err(|e| alloc::format!("{e:?}"))?;
            let buffer = metal_rust::Buffer::from_ffi_buffer(buffer);
            residency
                .add_allocation(ResidencyAllocation::Buffer(&buffer))
                .map_err(|e| alloc::format!("{e:?}"))?;
            retained_buffers.insert(key, buffer.clone());
            Ok(buffer)
        };
        for draw in &self.draws {
            let index = match &draw.call {
                RenderDrawCall::Indexed { binding, .. }
                | RenderDrawCall::IndexedIndirect { binding, .. } => Some(binding),
                _ => None,
            };
            if let Some(binding) = index {
                index_buffers.push(Some(import_draw_buffer(&binding.raw)?));
            } else {
                index_buffers.push(None);
            }
            let arguments = match &draw.call {
                RenderDrawCall::Indirect { arguments, .. }
                | RenderDrawCall::IndexedIndirect { arguments, .. } => Some(arguments),
                _ => None,
            };
            if let Some(raw) = arguments {
                argument_buffers.push(Some(import_draw_buffer(raw)?));
            } else {
                argument_buffers.push(None);
            }
        }
        residency.commit().map_err(|e| alloc::format!("{e:?}"))?;
        let pass =
            metal_rust::metal4::RenderPassDescriptor::new().map_err(|e| alloc::format!("{e:?}"))?;
        for ((color, texture), resolve) in self.colors.iter().zip(&textures).zip(&resolves) {
            match (color.clear, resolve) {
                (clear, Some(resolve)) => pass.set_color_attachment_resolve_actions(
                    color.index,
                    texture,
                    resolve,
                    clear.map(|color| ClearColor::new(color.r, color.g, color.b, color.a)),
                    color.store,
                ),
                (Some(clear), None) => pass.set_color_attachment(
                    color.index,
                    texture,
                    ClearColor::new(clear.r, clear.g, clear.b, clear.a),
                ),
                (None, None) => pass.set_color_attachment_load(color.index, texture),
            }
            .map_err(|e| alloc::format!("{e:?}"))?;
            if color.level != 0 || color.slice != 0 {
                pass.set_color_attachment_subresource(
                    color.index,
                    texture,
                    color.level as usize,
                    color.slice as usize,
                )
                .map_err(|e| alloc::format!("{e:?}"))?;
            }
        }
        if let (Some(depth), Some(texture)) = (&self.depth, &depth_texture) {
            match depth.clear {
                Some(value) => pass.set_depth32_attachment_clear(texture, value),
                None => pass.set_depth32_attachment_load(texture),
            }
            .map_err(|e| alloc::format!("{e:?}"))?;
            if depth.level != 0 || depth.slice != 0 {
                pass.set_depth_attachment_subresource(
                    texture,
                    depth.level as usize,
                    depth.slice as usize,
                )
                .map_err(|e| alloc::format!("{e:?}"))?;
            }
        }
        if let (Some(stencil), Some(texture)) = (&self.stencil, &stencil_texture) {
            match stencil.clear {
                Some(value) => pass.set_stencil_attachment_clear(texture, value),
                None => pass.set_stencil_attachment_load(texture),
            }
            .map_err(|e| alloc::format!("{e:?}"))?;
            if stencil.level != 0 || stencil.slice != 0 {
                pass.set_stencil_attachment_subresource(
                    texture,
                    stencil.level as usize,
                    stencil.slice as usize,
                )
                .map_err(|e| alloc::format!("{e:?}"))?;
            }
        }
        let allocator = device
            .new_mtl4_command_allocator()
            .map_err(|e| alloc::format!("{e:?}"))?;
        let mut command = device
            .new_mtl4_command_buffer()
            .map_err(|e| alloc::format!("{e:?}"))?
            .begin(&allocator, None)
            .map_err(|e| alloc::format!("{e:?}"))?;
        command
            .use_residency_set(&residency)
            .map_err(|e| alloc::format!("{e:?}"))?;
        for buffer in retained_buffers.values() {
            command.retain_buffer(buffer);
        }
        if let Some(surface) = &self.surface {
            let frame = surface.lock();
            if !frame.active {
                return Err("surface frame was already released".into());
            }
            let (drawable, residency) =
                frame.import().ok_or("surface frame was already released")?;
            command.retain_drawable(&drawable);
            command.retain_layer_residency_set(&residency);
        }
        let encoder = command
            .render_encoder(&pass, None)
            .map_err(|e| alloc::format!("{e:?}"))?;
        for (((draw, (vertex_table, fragment_table)), index_buffer), argument_buffer) in self
            .draws
            .iter()
            .zip(&tables)
            .zip(&index_buffers)
            .zip(&argument_buffers)
        {
            if !draw.reuse_previous_state {
                if let Some(table) = vertex_table {
                    encoder
                        .set_argument_table(
                            Some(table),
                            metal_rust::metal::RenderStages::RenderStageVertex,
                        )
                        .map_err(|e| alloc::format!("{e:?}"))?;
                }
                if let Some(table) = fragment_table {
                    encoder
                        .set_argument_table(
                            Some(table),
                            metal_rust::metal::RenderStages::RenderStageFragment,
                        )
                        .map_err(|e| alloc::format!("{e:?}"))?;
                }
                if !core::ptr::eq(&*draw.pipeline.device(), raw_device) {
                    return Err("render pipeline belongs to another device".into());
                }
                // SAFETY: the candidate retains the pipeline and queue orders access.
                let pipeline = unsafe {
                    metal_rust_ffi::RenderPipelineState::from_mtl_render_pipeline_state(
                        &draw.pipeline,
                    )
                };
                encoder
                    .set_render_pipeline_state(
                        &metal_rust::RenderPipelineState::from_ffi_render_pipeline_state(pipeline),
                    )
                    .map_err(|e| alloc::format!("{e:?}"))?;
                let depth = draw.depth_stencil.as_ref().map(|(raw, bias)| {
                // SAFETY: the captured native state remains live and belongs to this pipeline's device.
                let state = unsafe { metal_rust_ffi::__private::objects::metal::DepthStencilState::from_mtl_depth_stencil_state(raw) };
                (metal_rust::metal::DepthStencilState::from_ffi_depth_stencil_state(state), bias)
            });
                encoder
                    .set_depth_stencil_state(depth.as_ref().map(|(state, _)| state))
                    .map_err(|e| alloc::format!("{e:?}"))?;
                if let Some((_, bias)) = &depth {
                    encoder
                        .set_depth_bias(bias.constant as f32, bias.slope_scale, bias.clamp)
                        .map_err(|e| alloc::format!("{e:?}"))?;
                }
                encoder
                    .set_cull_mode(
                        draw.cull
                            .0
                            .try_into()
                            .map_err(|_| "unsupported cull mode")?,
                    )
                    .map_err(|e| alloc::format!("{e:?}"))?;
                encoder
                    .set_front_facing_winding(
                        draw.winding
                            .0
                            .try_into()
                            .map_err(|_| "unsupported winding")?,
                    )
                    .map_err(|e| alloc::format!("{e:?}"))?;
                encoder
                    .set_triangle_fill_mode(
                        draw.fill
                            .0
                            .try_into()
                            .map_err(|_| "unsupported fill mode")?,
                    )
                    .map_err(|e| alloc::format!("{e:?}"))?;
                if let Some(viewport) = draw.viewport {
                    encoder
                        .set_viewport(metal_rust::metal::Viewport::new(
                            viewport.originX,
                            viewport.originY,
                            viewport.width,
                            viewport.height,
                            viewport.znear,
                            viewport.zfar,
                        ))
                        .map_err(|e| alloc::format!("{e:?}"))?;
                }
                if let Some(scissor) = draw.scissor {
                    encoder
                        .set_scissor_rect(metal_rust::metal::ScissorRect {
                            x: scissor.x,
                            y: scissor.y,
                            width: scissor.width,
                            height: scissor.height,
                        })
                        .map_err(|e| alloc::format!("{e:?}"))?;
                }
                encoder
                    .set_stencil_reference_value(draw.stencil_reference)
                    .map_err(|e| alloc::format!("{e:?}"))?;
                if let Some([red, green, blue, alpha]) = draw.blend_color {
                    encoder
                        .set_blend_color(red, green, blue, alpha)
                        .map_err(|e| alloc::format!("{e:?}"))?;
                }
            }
            let primitive = match draw.primitive {
                MTLPrimitiveType::Point => metal_rust::PrimitiveType::Point,
                MTLPrimitiveType::Line => metal_rust::PrimitiveType::Line,
                MTLPrimitiveType::LineStrip => metal_rust::PrimitiveType::LineStrip,
                MTLPrimitiveType::Triangle => metal_rust::PrimitiveType::Triangle,
                MTLPrimitiveType::TriangleStrip => metal_rust::PrimitiveType::TriangleStrip,
                _ => return Err("unsupported primitive".into()),
            };
            match &draw.call {
                RenderDrawCall::Direct { first, count } => encoder
                    .draw_primitives_instanced_base_instance(
                        primitive,
                        *first as usize,
                        *count as usize,
                        draw.instance_count as usize,
                        draw.first_instance as usize,
                    )
                    .map_err(|e| alloc::format!("{e:?}"))?,
                RenderDrawCall::Indexed {
                    binding,
                    first,
                    count,
                    base_vertex,
                } => {
                    let (index_type, stride) = match binding.format {
                        wgt::IndexFormat::Uint16 => {
                            (metal_rust::metal::IndexType::IndexTypeUInt16, 2u64)
                        }
                        wgt::IndexFormat::Uint32 => {
                            (metal_rust::metal::IndexType::IndexTypeUInt32, 4u64)
                        }
                    };
                    let skip = u64::from(*first)
                        .checked_mul(stride)
                        .ok_or("index offset overflow")?;
                    let start = binding
                        .offset
                        .checked_add(skip)
                        .ok_or("index offset overflow")?;
                    let end = binding
                        .offset
                        .checked_add(binding.size)
                        .ok_or("index range overflow")?;
                    if start > end {
                        return Err("index start exceeds binding".into());
                    }
                    encoder
                        .draw_indexed_primitives_base(
                            primitive,
                            index_buffer.as_ref().ok_or("missing index buffer")?,
                            metal_rust::metal4::IndexedDraw {
                                index_count: *count as usize,
                                index_type,
                                index_range: usize::try_from(start)
                                    .map_err(|_| "index offset overflow")?
                                    ..usize::try_from(end).map_err(|_| "index end overflow")?,
                                instance_count: draw.instance_count as usize,
                                base_vertex: *base_vertex as isize,
                                base_instance: draw.first_instance as usize,
                            },
                        )
                        .map_err(|e| alloc::format!("{e:?}"))?;
                }
                RenderDrawCall::Indirect { offset, .. } => encoder
                    .draw_primitives_indirect(
                        primitive,
                        argument_buffer.as_ref().ok_or("missing indirect buffer")?,
                        *offset,
                    )
                    .map_err(|e| alloc::format!("{e:?}"))?,
                RenderDrawCall::IndexedIndirect {
                    binding, offset, ..
                } => {
                    let index_type = match binding.format {
                        wgt::IndexFormat::Uint16 => metal_rust::metal::IndexType::IndexTypeUInt16,
                        wgt::IndexFormat::Uint32 => metal_rust::metal::IndexType::IndexTypeUInt32,
                    };
                    let end = binding
                        .offset
                        .checked_add(binding.size)
                        .ok_or("index range overflow")?;
                    encoder
                        .draw_indexed_primitives_indirect(
                            primitive,
                            index_type,
                            index_buffer.as_ref().ok_or("missing index buffer")?,
                            usize::try_from(binding.offset).map_err(|_| "index offset overflow")?
                                ..usize::try_from(end).map_err(|_| "index end overflow")?,
                            argument_buffer.as_ref().ok_or("missing indirect buffer")?,
                            *offset,
                        )
                        .map_err(|e| alloc::format!("{e:?}"))?;
                }
            }
        }
        encoder.end().map_err(|e| alloc::format!("{e:?}"))?;
        command.end().map_err(|e| alloc::format!("{e:?}"))
    }
}

#[cfg(feature = "metal-rust")]
fn encode_metal4_render_table(
    device: &metal_rust::Device,
    residency: &metal_rust::metal::ResidencySet,
    groups: &[&Metal4ComputeBindings],
    vertices: &[RenderVertexBinding],
    sizes: &RenderStageSizes,
    raw_device: &ProtocolObject<dyn MTLDevice>,
) -> Result<Option<metal_rust::metal4::ArgumentTable>, String> {
    use metal_rust::metal::ResidencyAllocation;
    let max = |v: Option<u32>| v.map_or(0, |slot| slot as usize + 1);
    let words: Vec<u32> = sizes
        .bindings
        .iter()
        .map(|(binding, element)| {
            groups
                .iter()
                .flat_map(|group| &group.sizes)
                .find(|(key, _)| *key == (binding.group, binding.binding, *element))
                .map(|(_, size)| u32::try_from(*size).unwrap_or(u32::MAX))
                .unwrap_or_default()
        })
        .chain(
            vertices
                .iter()
                .map(|v| u32::try_from(v.3).unwrap_or(u32::MAX)),
        )
        .collect();
    let sizes_slot = if words.is_empty() {
        None
    } else {
        Some(sizes.slot.ok_or("missing render buffer-size slot")?)
    };
    let buffer_max = vertices
        .iter()
        .map(|v| v.0)
        .chain(groups.iter().flat_map(|g| g.buffers.iter().map(|v| v.0)))
        .chain(sizes_slot)
        .max();
    let texture_max = groups
        .iter()
        .flat_map(|g| g.textures.iter().map(|v| v.0))
        .max();
    let sampler_max = groups
        .iter()
        .flat_map(|g| g.samplers.iter().map(|v| v.0))
        .max();
    if buffer_max.is_none() && texture_max.is_none() && sampler_max.is_none() {
        return Ok(None);
    }
    let mut descriptor = metal_rust::metal4::ArgumentTableDescriptor::new();
    descriptor
        .set_max_buffer_bind_count(max(buffer_max))
        .map_err(|e| alloc::format!("{e:?}"))?;
    descriptor
        .set_max_texture_bind_count(max(texture_max))
        .map_err(|e| alloc::format!("{e:?}"))?;
    descriptor
        .set_max_sampler_state_bind_count(max(sampler_max))
        .map_err(|e| alloc::format!("{e:?}"))?;
    let table = device
        .new_mtl4_argument_table(&descriptor)
        .map_err(|e| alloc::format!("{e:?}"))?;
    for group in groups {
        group.apply(&table)?;
        for (_, raw, _) in &group.buffers {
            if !core::ptr::eq(&*raw.device(), raw_device) {
                return Err("buffer belongs to another device".into());
            }
            // SAFETY: the group retains this native buffer and the queue orders access.
            let buffer = unsafe { metal_rust_ffi::Buffer::from_mtl_buffer(raw) }
                .map_err(|e| alloc::format!("{e:?}"))?;
            residency
                .add_allocation(ResidencyAllocation::Buffer(
                    &metal_rust::Buffer::from_ffi_buffer(buffer),
                ))
                .map_err(|e| alloc::format!("{e:?}"))?;
        }
        for (_, raw) in &group.textures {
            if !core::ptr::eq(&*raw.device(), raw_device) {
                return Err("texture belongs to another device".into());
            }
            // SAFETY: the group retains this native texture and the queue orders access.
            let texture = metal_rust::Texture::from_ffi_texture(unsafe {
                metal_rust_ffi::Texture::from_mtl_texture(raw)
            });
            residency
                .add_allocation(ResidencyAllocation::Texture(&texture))
                .map_err(|e| alloc::format!("{e:?}"))?;
        }
    }
    for (slot, raw, offset, _) in vertices {
        if !core::ptr::eq(&*raw.device(), raw_device) {
            return Err("vertex buffer belongs to another device".into());
        }
        // SAFETY: the draw retains this native buffer and the queue orders access.
        let buffer = metal_rust::Buffer::from_ffi_buffer(
            unsafe { metal_rust_ffi::Buffer::from_mtl_buffer(raw) }
                .map_err(|e| alloc::format!("{e:?}"))?,
        );
        table
            .set_buffer(&buffer, *offset, *slot as usize)
            .map_err(|e| alloc::format!("{e:?}"))?;
        residency
            .add_allocation(ResidencyAllocation::Buffer(&buffer))
            .map_err(|e| alloc::format!("{e:?}"))?;
    }
    if let Some(slot) = sizes_slot {
        let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let buffer = device
            .new_buffer(bytes.len(), metal_rust::ResourceOptions::SHARED)
            .map_err(|e| alloc::format!("{e:?}"))?;
        buffer
            .write(0, &bytes)
            .map_err(|e| alloc::format!("{e:?}"))?;
        table
            .set_buffer(&buffer, 0, slot as usize)
            .map_err(|e| alloc::format!("{e:?}"))?;
        residency
            .add_allocation(ResidencyAllocation::Buffer(&buffer))
            .map_err(|e| alloc::format!("{e:?}"))?;
    }
    Ok(Some(table))
}

#[cfg(feature = "metal-rust")]
#[derive(Debug)]
enum Metal4Dispatch {
    Direct([u32; 3]),
    Indirect {
        buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        offset: usize,
    },
}

#[cfg(feature = "metal-rust")]
#[derive(Debug)]
struct Metal4BindingVersion {
    groups: Vec<Metal4ComputeBindings>,
    sizes: Option<(u32, Vec<u32>)>,
    immediates: Option<(u32, Vec<u32>)>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    workgroup_size: [usize; 3],
    threadgroup_memory: Vec<u32>,
}

#[cfg(feature = "metal-rust")]
#[derive(Debug)]
struct ComputeCandidate {
    active: bool,
    pipeline: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    size_slot: Option<u32>,
    immediate_slot: Option<u32>,
    size_bindings: Vec<(naga::ResourceBinding, u32)>,
    groups: Vec<Option<Metal4ComputeBindings>>,
    group_order: Vec<usize>,
    workgroup_size: [usize; 3],
    threadgroup_memory: Vec<u32>,
    dispatches: Vec<Metal4Dispatch>,
    versions: Vec<Metal4BindingVersion>,
}

#[cfg(feature = "metal-rust")]
impl ComputeCandidate {
    fn new() -> Self {
        Self {
            active: true,
            pipeline: None,
            size_slot: None,
            immediate_slot: None,
            size_bindings: Vec::new(),
            groups: iter::repeat_with(|| None)
                .take(crate::MAX_BIND_GROUPS)
                .collect(),
            group_order: Vec::new(),
            workgroup_size: [0; 3],
            threadgroup_memory: Vec::new(),
            dispatches: Vec::new(),
            versions: Vec::new(),
        }
    }
    fn record(&mut self, dispatch: Metal4Dispatch, immediates: &[u32]) -> Option<()> {
        let pipeline = self.pipeline.as_ref()?.clone();
        // Groups may come from different pipeline layouts. Apply their native
        // slots in set_bind_group order so the most recent write wins.
        let groups: Vec<_> = self
            .group_order
            .iter()
            .filter_map(|&index| self.groups[index].clone())
            .collect();
        let words: Vec<u32> = self
            .size_bindings
            .iter()
            .map(|(binding, element)| {
                groups
                    .iter()
                    .flat_map(|group| &group.sizes)
                    .find(|(key, _)| *key == (binding.group, binding.binding, *element))
                    .map(|(_, size)| u32::try_from(*size).unwrap_or(u32::MAX))
                    .unwrap_or_default()
            })
            .collect();
        let sizes = if words.is_empty() {
            None
        } else {
            Some((self.size_slot?, words))
        };
        let immediates = match self.immediate_slot {
            Some(slot) if !immediates.is_empty() => Some((slot, immediates.to_vec())),
            Some(_) => return None,
            None => None,
        };
        self.dispatches.push(dispatch);
        self.versions.push(Metal4BindingVersion {
            groups,
            sizes,
            immediates,
            pipeline,
            workgroup_size: self.workgroup_size,
            threadgroup_memory: self.threadgroup_memory.clone(),
        });
        Some(())
    }
    unsafe fn encode(
        &self,
        raw_device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<metal_rust::metal4::EndedCommandBuffer, String> {
        let raw_pipeline = self.pipeline.as_ref().ok_or("no compute pipeline")?;
        if !core::ptr::eq(&*raw_pipeline.device(), raw_device) {
            return Err("compute pipeline belongs to another device".into());
        }
        // SAFETY: device and pipeline are retained and GPU synchronization is managed by the queue.
        let device = metal_rust::Device::from_ffi_device(unsafe {
            metal_rust_ffi::Device::from_mtl_device(raw_device)
        });
        let pipeline = metal_rust::ComputePipelineState::from_ffi_compute_pipeline_state(unsafe {
            metal_rust_ffi::ComputePipelineState::from_mtl_compute_pipeline_state(raw_pipeline)
        });
        // SAFETY: the candidate was captured from this command buffer's wgpu pipeline and bind groups.
        unsafe {
            encode_metal4_compute_dispatches(
                &device,
                &pipeline,
                &[],
                None,
                &self.dispatches,
                Some(&self.versions),
                (self.workgroup_size, &self.threadgroup_memory),
            )
        }
    }
}

// Any state in this struct that may be dirty after an abandoned encoding must
// be reset in `discard_encoding` for possible encoder reuse.
pub struct CommandEncoder {
    shared: Arc<AdapterShared>,
    queue_shared: Arc<QueueShared>,
    raw_cmd_buf: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    submission_gate: Option<Retained<ProtocolObject<dyn MTLSharedEvent>>>,
    state: CommandState,
    temp: Temp,
    counters: Arc<wgt::HalCounters>,
    /// Indirect-command-buffer generation work queued by multi-draw calls
    /// during render-pass recording, encoded (into the command buffer wgpu-core
    /// schedules before the pass) by
    /// [`encode_deferred_multi_draws`](crate::CommandEncoder::encode_deferred_multi_draws).
    deferred_multi_draws: Vec<icb::IcbGenerationRequest>,
    /// Objects that must stay alive until the command buffers recorded by this
    /// encoder finish executing; drained into the next finished
    /// [`CommandBuffer`] so submission keep-alive doesn't depend on
    /// [`Settings::retain_command_buffer_references`].
    deferred_multi_draw_resources: Vec<icb::IcbExecutionResources>,
    /// The device's ICB lowering state; see [`Device::icb`].
    icb: Option<Arc<icb::IcbContext>>,
    #[cfg(feature = "metal-rust")]
    deferred_transfers: Option<Vec<DeferredTransfer>>,
    #[cfg(feature = "metal-rust")]
    compute_candidate: Option<ComputeCandidate>,
    #[cfg(feature = "metal-rust")]
    render_candidate: Option<RenderCandidate>,
}

impl fmt::Debug for CommandEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandEncoder")
            .field("raw_cmd_buf", &self.raw_cmd_buf)
            .finish()
    }
}

unsafe impl Send for CommandEncoder {}
unsafe impl Sync for CommandEncoder {}

#[derive(Debug)]
pub struct CommandBuffer {
    raw: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    submission_gate: Option<Retained<ProtocolObject<dyn MTLSharedEvent>>>,
    queue_shared: Arc<QueueShared>,
    /// Keeps ICBs and their argument buffers alive for the lifetime of this
    /// command buffer even when Metal is not retaining encoded references.
    _icb_resources: Vec<icb::IcbExecutionResources>,
    #[cfg(feature = "metal-rust")]
    deferred_transfers: Vec<DeferredTransfer>,
    #[cfg(feature = "metal-rust")]
    compute_candidate: Option<ComputeCandidate>,
    #[cfg(feature = "metal-rust")]
    render_candidate: Option<RenderCandidate>,
}

#[cfg(feature = "metal-rust")]
impl CommandBuffer {
    /// Encodes this buffer's deferred transfers with a Metal 4 compute encoder.
    /// Returns `None` if this command buffer has no deferred transfers.
    ///
    /// # Safety
    /// The caller must use the originating device, submit the returned buffer
    /// at the original queue position, and synchronize all accesses to these
    /// resources. Do not also submit the legacy command buffer for execution.
    pub unsafe fn metal4_encode_transfers(
        &self,
        device: &Device,
    ) -> Result<Option<metal_rust::metal4::EndedCommandBuffer>, String> {
        // SAFETY: the caller supplies the originating live device.
        unsafe { self.metal4_encode_transfers_on(&device.shared.device) }
    }

    /// Internal queue-side lowering using the queue's native device.
    unsafe fn metal4_encode_transfers_on(
        &self,
        raw_device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Option<metal_rust::metal4::EndedCommandBuffer>, String> {
        use metal_rust::metal::{ResidencyAllocation, ResidencySetDescriptor, Stages};
        use metal_rust::metal4::VisibilityOptions;

        if self.deferred_transfers.is_empty() {
            return Ok(None);
        }
        // SAFETY: the queue retains this live native device.
        let native = metal_rust::Device::from_ffi_device(unsafe {
            metal_rust_ffi::Device::from_mtl_device(raw_device)
        });
        let import = |buffer: &Buffer| -> Result<metal_rust::Buffer, String> {
            if !core::ptr::eq(&*buffer.raw.device(), raw_device) {
                return Err("buffer belongs to another Metal device".into());
            }
            // SAFETY: the command buffer retains this live native buffer.
            let buffer = unsafe { metal_rust_ffi::Buffer::from_mtl_buffer(&buffer.raw) }
                .map_err(|e| alloc::format!("{e:?}"))?;
            Ok(metal_rust::Buffer::from_ffi_buffer(buffer))
        };
        let allocator = native
            .new_mtl4_command_allocator()
            .map_err(|e| alloc::format!("{e:?}"))?;
        let residency = native
            .new_residency_set(&ResidencySetDescriptor::new().map_err(|e| alloc::format!("{e:?}"))?)
            .map_err(|e| alloc::format!("{e:?}"))?;
        enum ImportedTransfer {
            Buffers(metal_rust::Buffer, Option<metal_rust::Buffer>),
            Textures(metal_rust::metal::Texture, metal_rust::metal::Texture),
            BufferTexture(metal_rust::Buffer, metal_rust::metal::Texture),
        }
        let import_texture = |texture: &ProtocolObject<dyn MTLTexture>| -> Result<metal_rust::metal::Texture, String> {
            if !core::ptr::eq(&*texture.device(), raw_device) {
                return Err("texture belongs to another Metal device".into());
            }
            // SAFETY: the command buffer retains this texture and the queue orders its GPU use.
            let texture = unsafe { metal_rust_ffi::Texture::from_mtl_texture(texture) };
            Ok(metal_rust::metal::Texture::from_ffi_texture(texture))
        };
        let mut imported = Vec::with_capacity(self.deferred_transfers.len());
        for transfer in &self.deferred_transfers {
            let buffers = match transfer {
                DeferredTransfer::Clear { buffer, .. } => {
                    let buffer = import(buffer)?;
                    residency
                        .add_allocation(ResidencyAllocation::Buffer(&buffer))
                        .map_err(|e| alloc::format!("{e:?}"))?;
                    ImportedTransfer::Buffers(buffer, None)
                }
                DeferredTransfer::Copy {
                    source,
                    destination,
                    ..
                } => {
                    let source = import(source)?;
                    let destination = import(destination)?;
                    residency
                        .add_allocations(&[
                            ResidencyAllocation::Buffer(&source),
                            ResidencyAllocation::Buffer(&destination),
                        ])
                        .map_err(|e| alloc::format!("{e:?}"))?;
                    ImportedTransfer::Buffers(source, Some(destination))
                }
                DeferredTransfer::BufferTexture {
                    buffer, texture, ..
                } => {
                    let buffer = import(buffer)?;
                    let texture = import_texture(texture)?;
                    residency
                        .add_allocations(&[
                            ResidencyAllocation::Buffer(&buffer),
                            ResidencyAllocation::Texture(&texture),
                        ])
                        .map_err(|e| alloc::format!("{e:?}"))?;
                    ImportedTransfer::BufferTexture(buffer, texture)
                }
                DeferredTransfer::CopyTexture {
                    source,
                    destination,
                    ..
                } => {
                    let source = import_texture(source)?;
                    let destination = import_texture(destination)?;
                    residency
                        .add_allocations(&[
                            ResidencyAllocation::Texture(&source),
                            ResidencyAllocation::Texture(&destination),
                        ])
                        .map_err(|e| alloc::format!("{e:?}"))?;
                    ImportedTransfer::Textures(source, destination)
                }
            };
            imported.push(buffers);
        }
        residency.commit().map_err(|e| alloc::format!("{e:?}"))?;
        let mut command = native
            .new_mtl4_command_buffer()
            .map_err(|e| alloc::format!("{e:?}"))?
            .begin(&allocator, None)
            .map_err(|e| alloc::format!("{e:?}"))?;
        command
            .use_residency_set(&residency)
            .map_err(|e| alloc::format!("{e:?}"))?;
        let encoder = command
            .compute_encoder()
            .map_err(|e| alloc::format!("{e:?}"))?;
        for (index, (transfer, resources)) in
            self.deferred_transfers.iter().zip(&imported).enumerate()
        {
            if index != 0 {
                encoder
                    .barrier_after_encoder_stages(
                        Stages::StageBlit,
                        Stages::StageBlit,
                        VisibilityOptions::VisibilityOptionDevice,
                    )
                    .map_err(|e| alloc::format!("{e:?}"))?;
            }
            match (transfer, resources) {
                (DeferredTransfer::Clear { range, .. }, ImportedTransfer::Buffers(source, _)) => {
                    let start =
                        usize::try_from(range.start).map_err(|_| "buffer offset exceeds usize")?;
                    let end =
                        usize::try_from(range.end).map_err(|_| "buffer offset exceeds usize")?;
                    encoder
                        .fill_buffer(source, start..end, 0)
                        .map_err(|e| alloc::format!("{e:?}"))?;
                }
                (
                    DeferredTransfer::Copy { region, .. },
                    ImportedTransfer::Buffers(source, destination),
                ) => {
                    let start = usize::try_from(region.src_offset)
                        .map_err(|_| "buffer offset exceeds usize")?;
                    let length = usize::try_from(region.size.get())
                        .map_err(|_| "buffer size exceeds usize")?;
                    let end = start.checked_add(length).ok_or("buffer range overflow")?;
                    let offset = usize::try_from(region.dst_offset)
                        .map_err(|_| "buffer offset exceeds usize")?;
                    encoder
                        .copy_buffer(
                            source,
                            start..end,
                            destination.as_ref().expect("copy destination"),
                            offset,
                        )
                        .map_err(|e| alloc::format!("{e:?}"))?;
                }
                (
                    DeferredTransfer::BufferTexture {
                        region,
                        extent,
                        options,
                        upload,
                        ..
                    },
                    ImportedTransfer::BufferTexture(buffer, texture),
                ) => {
                    let base = &region.texture_base;
                    let row = region.buffer_layout.bytes_per_row.unwrap_or(0) as usize;
                    let image = if *upload && extent.depth == 1 {
                        0
                    } else {
                        region
                            .buffer_layout
                            .rows_per_image
                            .map_or(0, |v| v as usize * row)
                    };
                    let layout = metal_rust::metal4::BufferImageLayout {
                        offset: region.buffer_layout.offset as usize,
                        bytes_per_row: row,
                        bytes_per_image: image,
                    };
                    let origin = metal_rust::metal::Origin::new(
                        base.origin.x as usize,
                        base.origin.y as usize,
                        base.origin.z as usize,
                    );
                    let size = metal_rust::metal::Size::new(
                        extent.width as usize,
                        extent.height as usize,
                        extent.depth as usize,
                    );
                    let option = metal_rust::metal::BlitOption::from_bits(options.0)
                        .ok_or("unsupported blit options")?;
                    if *upload {
                        encoder.copy_buffer_to_texture(
                            buffer,
                            layout,
                            size,
                            texture,
                            metal_rust::metal4::TextureOriginSelection {
                                slice: base.array_layer as usize,
                                level: base.mip_level as usize,
                                origin,
                            },
                            Some(option),
                        )
                    } else {
                        encoder.copy_texture_to_buffer(
                            texture,
                            metal_rust::metal4::TextureRegionSelection {
                                slice: base.array_layer as usize,
                                level: base.mip_level as usize,
                                region: metal_rust::metal::Region::new(origin, size),
                            },
                            buffer,
                            layout,
                            Some(option),
                        )
                    }
                    .map_err(|e| alloc::format!("{e:?}"))?;
                }
                (
                    DeferredTransfer::CopyTexture { region, .. },
                    ImportedTransfer::Textures(source, destination),
                ) => {
                    let src = &region.src_base;
                    let dst = &region.dst_base;
                    let origin = |v: &wgt::Origin3d| {
                        metal_rust::metal::Origin::new(v.x as usize, v.y as usize, v.z as usize)
                    };
                    encoder
                        .copy_texture_region(
                            source,
                            metal_rust::metal4::TextureRegionSelection {
                                slice: src.array_layer as usize,
                                level: src.mip_level as usize,
                                region: metal_rust::metal::Region::new(
                                    origin(&src.origin),
                                    metal_rust::metal::Size::new(
                                        region.size.width as usize,
                                        region.size.height as usize,
                                        region.size.depth as usize,
                                    ),
                                ),
                            },
                            destination,
                            metal_rust::metal4::TextureOriginSelection {
                                slice: dst.array_layer as usize,
                                level: dst.mip_level as usize,
                                origin: origin(&dst.origin),
                            },
                        )
                        .map_err(|e| alloc::format!("{e:?}"))?;
                }
                _ => return Err("transfer resources do not match operation".into()),
            }
        }
        encoder.end().map_err(|e| alloc::format!("{e:?}"))?;
        command.end().map(Some).map_err(|e| alloc::format!("{e:?}"))
    }
}

impl crate::DynCommandBuffer for CommandBuffer {}

unsafe impl Send for CommandBuffer {}
unsafe impl Sync for CommandBuffer {}

#[derive(Debug)]
pub struct PipelineCache;

impl crate::DynPipelineCache for PipelineCache {}

#[derive(Debug)]
pub struct AccelerationStructure {
    raw: Retained<ProtocolObject<dyn MTLAccelerationStructure>>,
}

impl AccelerationStructure {
    fn as_raw(&self) -> NonNull<ProtocolObject<dyn MTLAccelerationStructure>> {
        unsafe { NonNull::new_unchecked(Retained::as_ptr(&self.raw) as *mut _) }
    }
}

impl crate::DynAccelerationStructure for AccelerationStructure {}
unsafe impl Send for AccelerationStructure {}
unsafe impl Sync for AccelerationStructure {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OsType {
    Macos,
    Ios,
    Tvos,
    VisionOs,
}

#[cfg(all(test, feature = "metal-rust"))]
mod metal4_execution_tests;
