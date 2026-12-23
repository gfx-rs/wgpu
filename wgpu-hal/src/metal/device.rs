use alloc::{
    borrow::{Cow, ToOwned as _},
    boxed::Box,
    sync::Arc,
    vec::Vec,
};
use core::{
    fmt,
    hash::{Hash, Hasher as _},
    mem::align_of,
    ptr::NonNull,
    sync::atomic,
};

use bytemuck::TransparentWrapper;
use hashbrown::HashMap;
use objc2::{
    available,
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::{ns_string, NSError, NSRange, NSString, NSUInteger};
use objc2_metal::{
    MTLAccelerationStructure, MTLBuffer, MTLCaptureManager, MTLCaptureScope, MTLCompileOptions,
    MTLComputePipelineDescriptor, MTLComputePipelineState, MTLCounterSampleBufferDescriptor,
    MTLCounterSet, MTLDepthClipMode, MTLDepthStencilDescriptor, MTLDevice, MTLFunction,
    MTLIndirectAccelerationStructureInstanceDescriptor, MTLLanguageVersion, MTLLibrary,
    MTLMathMode, MTLMeshRenderPipelineDescriptor, MTLMutability, MTLPackedFloat3,
    MTLPackedFloat4x3, MTLPipelineBufferDescriptorArray, MTLPipelineOption, MTLPixelFormat,
    MTLPrimitiveTopologyClass, MTLRenderPipelineColorAttachmentDescriptorArray,
    MTLRenderPipelineDescriptor, MTLResource, MTLResourceID, MTLResourceOptions,
    MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMipFilter, MTLSamplerState, MTLSize,
    MTLStencilDescriptor, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureType,
    MTLTextureUsage, MTLTriangleFillMode, MTLVertexDescriptor, MTLVertexStepFunction,
};
use wgpu_sync::{Condvar, CondvarMutex};

use super::{adapter::MAX_BUFFERS, conv, AttachmentInfo, PassthroughShader, ShaderModuleSource};
use crate::{auxil::map_naga_stage, DropCallback, DropGuard, TlasInstance};

type DeviceResult<T> = Result<T, crate::DeviceError>;

/// True on arm64_32 (watchOS ILP32) targets.
///
/// There are no Apple OSes that support both 32-bit applications and Metal,
/// so `target_pointer_width = "32"` is a reliable proxy for ILP32 watchOS
/// devices (Apple Watch S4–S9, SE, Ultra). Several AGXMetalS4 driver bugs
/// require workarounds gated on this flag.
const IS_WATCHOS_ILP32: bool = cfg!(target_pointer_width = "32");

struct CompiledShader {
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    function: Retained<ProtocolObject<dyn MTLFunction>>,
    wg_size: MTLSize,
    wg_memory_sizes: Vec<u32>,

    /// Bindings of WGSL `storage` globals that contain variable-sized arrays,
    /// paired with a binding-array element index when applicable.
    ///
    /// In order to implement bounds checks and the `arrayLength` function for
    /// WGSL runtime-sized arrays, we pass the entry point a struct with a
    /// `u32` member for each such binding. For ordinary storage buffers the
    /// element index is zero; for storage binding arrays there is one entry per
    /// layout element. Each member holds that element's total size in bytes---
    /// the size of the `Buffer` supplying its contents for the draw or dispatch.
    sized_bindings: Vec<(naga::ResourceBinding, u32)>,

    immutable_buffer_mask: usize,
}

fn create_stencil_desc(
    face: &wgt::StencilFaceState,
    read_mask: u32,
    write_mask: u32,
) -> Retained<MTLStencilDescriptor> {
    let desc = MTLStencilDescriptor::new();
    desc.setStencilCompareFunction(conv::map_compare_function(face.compare));
    desc.setReadMask(read_mask);
    desc.setWriteMask(write_mask);
    desc.setStencilFailureOperation(conv::map_stencil_op(face.fail_op));
    desc.setDepthFailureOperation(conv::map_stencil_op(face.depth_fail_op));
    desc.setDepthStencilPassOperation(conv::map_stencil_op(face.pass_op));
    desc
}

fn create_depth_stencil_desc(
    state: &wgt::DepthStencilState,
) -> Retained<MTLDepthStencilDescriptor> {
    let desc = MTLDepthStencilDescriptor::new();
    desc.setDepthCompareFunction(conv::map_compare_function(
        state.depth_compare.unwrap_or_default(),
    ));
    desc.setDepthWriteEnabled(state.depth_write_enabled.unwrap_or_default());
    let s = &state.stencil;
    if s.is_enabled() {
        let front_desc = create_stencil_desc(&s.front, s.read_mask, s.write_mask);
        desc.setFrontFaceStencil(Some(&front_desc));
        let back_desc = create_stencil_desc(&s.back, s.read_mask, s.write_mask);
        desc.setBackFaceStencil(Some(&back_desc));
    }
    desc
}

#[allow(
    clippy::mut_from_ref,
    reason = "MTLBuffer shared contents are writable through `&MTLBuffer`"
)]
fn bindless_id_table_mut(
    buffer: &ProtocolObject<dyn MTLBuffer>,
    count: u32,
) -> &mut [MTLResourceID] {
    let ptr = buffer.contents().cast::<u8>().as_ptr();
    // SAFETY: The buffer is aligned to the size of `MTLResourceID`.
    assert_eq!(ptr as usize % align_of::<MTLResourceID>(), 0);
    let ptr = ptr.cast::<MTLResourceID>();
    unsafe { core::slice::from_raw_parts_mut(ptr, count as usize) }
}

const fn convert_vertex_format_to_naga(format: wgt::VertexFormat) -> nt::VertexFormat {
    match format {
        wgt::VertexFormat::Uint8 => nt::VertexFormat::Uint8,
        wgt::VertexFormat::Uint8x2 => nt::VertexFormat::Uint8x2,
        wgt::VertexFormat::Uint8x4 => nt::VertexFormat::Uint8x4,
        wgt::VertexFormat::Sint8 => nt::VertexFormat::Sint8,
        wgt::VertexFormat::Sint8x2 => nt::VertexFormat::Sint8x2,
        wgt::VertexFormat::Sint8x4 => nt::VertexFormat::Sint8x4,
        wgt::VertexFormat::Unorm8 => nt::VertexFormat::Unorm8,
        wgt::VertexFormat::Unorm8x2 => nt::VertexFormat::Unorm8x2,
        wgt::VertexFormat::Unorm8x4 => nt::VertexFormat::Unorm8x4,
        wgt::VertexFormat::Snorm8 => nt::VertexFormat::Snorm8,
        wgt::VertexFormat::Snorm8x2 => nt::VertexFormat::Snorm8x2,
        wgt::VertexFormat::Snorm8x4 => nt::VertexFormat::Snorm8x4,
        wgt::VertexFormat::Uint16 => nt::VertexFormat::Uint16,
        wgt::VertexFormat::Uint16x2 => nt::VertexFormat::Uint16x2,
        wgt::VertexFormat::Uint16x4 => nt::VertexFormat::Uint16x4,
        wgt::VertexFormat::Sint16 => nt::VertexFormat::Sint16,
        wgt::VertexFormat::Sint16x2 => nt::VertexFormat::Sint16x2,
        wgt::VertexFormat::Sint16x4 => nt::VertexFormat::Sint16x4,
        wgt::VertexFormat::Unorm16 => nt::VertexFormat::Unorm16,
        wgt::VertexFormat::Unorm16x2 => nt::VertexFormat::Unorm16x2,
        wgt::VertexFormat::Unorm16x4 => nt::VertexFormat::Unorm16x4,
        wgt::VertexFormat::Snorm16 => nt::VertexFormat::Snorm16,
        wgt::VertexFormat::Snorm16x2 => nt::VertexFormat::Snorm16x2,
        wgt::VertexFormat::Snorm16x4 => nt::VertexFormat::Snorm16x4,
        wgt::VertexFormat::Float16 => nt::VertexFormat::Float16,
        wgt::VertexFormat::Float16x2 => nt::VertexFormat::Float16x2,
        wgt::VertexFormat::Float16x4 => nt::VertexFormat::Float16x4,
        wgt::VertexFormat::Float32 => nt::VertexFormat::Float32,
        wgt::VertexFormat::Float32x2 => nt::VertexFormat::Float32x2,
        wgt::VertexFormat::Float32x3 => nt::VertexFormat::Float32x3,
        wgt::VertexFormat::Float32x4 => nt::VertexFormat::Float32x4,
        wgt::VertexFormat::Uint32 => nt::VertexFormat::Uint32,
        wgt::VertexFormat::Uint32x2 => nt::VertexFormat::Uint32x2,
        wgt::VertexFormat::Uint32x3 => nt::VertexFormat::Uint32x3,
        wgt::VertexFormat::Uint32x4 => nt::VertexFormat::Uint32x4,
        wgt::VertexFormat::Sint32 => nt::VertexFormat::Sint32,
        wgt::VertexFormat::Sint32x2 => nt::VertexFormat::Sint32x2,
        wgt::VertexFormat::Sint32x3 => nt::VertexFormat::Sint32x3,
        wgt::VertexFormat::Sint32x4 => nt::VertexFormat::Sint32x4,
        wgt::VertexFormat::Unorm10_10_10_2 => nt::VertexFormat::Unorm10_10_10_2,
        wgt::VertexFormat::Snorm10_10_10_2 => nt::VertexFormat::Snorm10_10_10_2,
        wgt::VertexFormat::Unorm8x4Bgra => nt::VertexFormat::Unorm8x4Bgra,

        wgt::VertexFormat::Float64
        | wgt::VertexFormat::Float64x2
        | wgt::VertexFormat::Float64x3
        | wgt::VertexFormat::Float64x4 => {
            unimplemented!()
        }
    }
}

/// Maximum number of compiled `MTLLibrary` entries retained per device.
const MAX_CACHED_LIBRARIES: usize = 256;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct MtlLibraryKey {
    msl_hash: u64,
    msl_len: usize,
    language_version: usize,
    preserve_invariance: bool,
    enable_logging: bool,
}

struct CachedMtlLibrary {
    source: Box<str>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    last_used: u64,
}

#[derive(Default)]
pub(super) struct MtlLibraryCache {
    entries: HashMap<MtlLibraryKey, CachedMtlLibrary>,
    tick: u64,
}

impl fmt::Debug for MtlLibraryCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MtlLibraryCache")
            .field("len", &self.entries.len())
            .finish()
    }
}

impl MtlLibraryCache {
    fn key(
        source: &str,
        msl_version: MTLLanguageVersion,
        preserve_invariance: bool,
        enable_logging: bool,
    ) -> MtlLibraryKey {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        source.hash(&mut hasher);
        MtlLibraryKey {
            msl_hash: hasher.finish(),
            msl_len: source.len(),
            language_version: msl_version.0,
            preserve_invariance,
            enable_logging,
        }
    }

    fn get(
        &mut self,
        key: MtlLibraryKey,
        source: &str,
    ) -> Option<Retained<ProtocolObject<dyn MTLLibrary>>> {
        let tick = &mut self.tick;
        let entry = self.entries.get_mut(&key)?;
        if entry.source.as_ref() != source {
            return None;
        }
        *tick = tick.wrapping_add(1);
        entry.last_used = *tick;
        Some(entry.library.clone())
    }

    fn insert_or_get(
        &mut self,
        key: MtlLibraryKey,
        source: &str,
        library: Retained<ProtocolObject<dyn MTLLibrary>>,
    ) -> Retained<ProtocolObject<dyn MTLLibrary>> {
        if let Some(existing) = self.get(key, source) {
            return existing;
        }
        if self.entries.len() >= MAX_CACHED_LIBRARIES {
            if let Some(evict_key) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, _)| *k)
            {
                self.entries.remove(&evict_key);
            }
        }
        self.tick = self.tick.wrapping_add(1);
        let last_used = self.tick;
        self.entries.insert(
            key,
            CachedMtlLibrary {
                source: source.into(),
                library: library.clone(),
                last_used,
            },
        );
        library
    }
}

/// Compile MSL source with the options this backend uses for every library
/// it builds itself, whether naga-generated or hand-written.
pub(super) fn compile_msl_library_with_invariance(
    device: &ProtocolObject<dyn MTLDevice>,
    msl_version: MTLLanguageVersion,
    preserve_invariance: bool,
    enable_logging: bool,
    source: &str,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, Retained<NSError>> {
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(msl_version);

    // https://developer.apple.com/documentation/metal/mtlcompileoptions/preserveinvariance
    if preserve_invariance && available!(macos = 11.0, ios = 13.0, tvos = 14.0, visionos = 1.0) {
        options.setPreserveInvariance(true);
    }

    if available!(macos = 15.0, ios = 18.0, tvos = 18.0, visionos = 2.0) {
        options.setMathMode(MTLMathMode::Relaxed);
    } else {
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
    }

    // Shader logging (`debugPrintf`) is only wanted for user shaders.
    if enable_logging {
        options.setEnableLogging(true);
    }

    device.newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
}

/// Compile MSL source with the options this backend uses for every library
/// it builds itself, whether naga-generated or hand-written.
pub(super) fn compile_msl_library(
    device: &ProtocolObject<dyn MTLDevice>,
    msl_version: MTLLanguageVersion,
    enable_logging: bool,
    source: &str,
) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, Retained<NSError>> {
    compile_msl_library_with_invariance(device, msl_version, true, enable_logging, source)
}

fn collect_stage_bindings(
    module: &naga::Module,
    module_info: &naga::valid::ModuleInfo,
    ep_index: usize,
    ep_resources: &naga::back::msl::EntryPointResources,
    layout: &super::PipelineLayout,
    has_vertex_pulling: bool,
) -> (Vec<u32>, Vec<(naga::ResourceBinding, u32)>, usize) {
    let ep_info = &module_info.get_entry_point(ep_index);
    let mut wg_memory_sizes = Vec::new();
    let mut sized_bindings = Vec::new();
    let mut ep_uses_sized_binding = false;
    let mut immutable_buffer_mask = 0;
    for (var_handle, var) in module.global_variables.iter() {
        match var.space {
            naga::AddressSpace::WorkGroup if !ep_info[var_handle].is_empty() => {
                let size = module.types[var.ty].inner.size(module.to_ctx());
                wg_memory_sizes.push(size);
            }
            naga::AddressSpace::Uniform | naga::AddressSpace::Storage { .. } => {
                let br = match var.binding {
                    Some(br) => br,
                    None => continue,
                };
                let storage_access_store = match var.space {
                    naga::AddressSpace::Storage { access } => {
                        access.contains(naga::StorageAccess::STORE)
                    }
                    _ => false,
                };

                // check for an immutable buffer
                if !ep_info[var_handle].is_empty() && !storage_access_store {
                    let slot = ep_resources.resources[&br].buffer.unwrap();
                    immutable_buffer_mask |= 1 << slot;
                }

                if module.types[var.ty]
                    .inner
                    .needs_host_buffer_byte_size(&module.types)
                {
                    if !ep_info[var_handle].is_empty() {
                        ep_uses_sized_binding = true;
                    }
                    let n = match module.types[var.ty].inner {
                        naga::TypeInner::BindingArray { size, .. } => {
                            let from_shader = match size {
                                naga::ArraySize::Constant(n) => n.get(),
                                naga::ArraySize::Pending(_) | naga::ArraySize::Dynamic => 0,
                            };
                            let from_layout = layout
                                .binding_array_length_map
                                .get(&br)
                                .copied()
                                .unwrap_or(0);
                            from_shader.max(from_layout).max(1)
                        }
                        _ => 1,
                    };
                    sized_bindings.extend((0..n).map(|i| (br, i)));
                }
            }
            _ => {}
        }
    }
    if !ep_uses_sized_binding && !has_vertex_pulling {
        sized_bindings.clear();
    }
    (wg_memory_sizes, sized_bindings, immutable_buffer_mask)
}

impl super::Device {
    fn msl_options(
        &self,
        runtime_checks: wgt::ShaderRuntimeChecks,
        zero_initialize_workgroup_memory: bool,
        per_entry_point_map: naga::back::msl::EntryPointResourceMap,
    ) -> naga::back::msl::Options {
        let bounds_check_policy = if runtime_checks.bounds_checks {
            naga::proc::BoundsCheckPolicy::Restrict
        } else {
            naga::proc::BoundsCheckPolicy::Unchecked
        };

        naga::back::msl::Options {
            lang_version: match self.shared.private_caps.msl_version {
                #[allow(deprecated)]
                MTLLanguageVersion::Version1_0 => (1, 0),
                MTLLanguageVersion::Version1_1 => (1, 1),
                MTLLanguageVersion::Version1_2 => (1, 2),
                MTLLanguageVersion::Version2_0 => (2, 0),
                MTLLanguageVersion::Version2_1 => (2, 1),
                MTLLanguageVersion::Version2_2 => (2, 2),
                MTLLanguageVersion::Version2_3 => (2, 3),
                MTLLanguageVersion::Version2_4 => (2, 4),
                MTLLanguageVersion::Version3_0 => (3, 0),
                MTLLanguageVersion::Version3_1 => (3, 1),
                MTLLanguageVersion::Version3_2 => (3, 2),
                MTLLanguageVersion::Version4_0 => (4, 0),
                // Newer version, fall back to 4.0
                _ => (4, 0),
            },
            inline_samplers: Default::default(),
            spirv_cross_compatibility: false,
            fake_missing_bindings: false,
            per_entry_point_map,
            bounds_check_policies: naga::proc::BoundsCheckPolicies {
                index: bounds_check_policy,
                buffer: bounds_check_policy,
                image_load: bounds_check_policy,
                // TODO: support bounds checks on binding arrays
                binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
            },
            zero_initialize_workgroup_memory,
            force_loop_bounding: runtime_checks.force_loop_bounding,
            task_dispatch_limits: runtime_checks.task_shader_dispatch_tracking.then_some(
                naga::back::TaskDispatchLimits {
                    max_mesh_workgroups_per_dim: self.limits.max_mesh_workgroups_per_dimension,
                    max_mesh_workgroups_total: self.limits.max_mesh_workgroup_total_count,
                },
            ),
            mesh_shader_primitive_indices_clamp: runtime_checks.mesh_shader_primitive_indices_clamp,
            emit_int_div_checks: runtime_checks.int_div_checks,
            ray_query_initialization_tracking: runtime_checks.ray_query_initialization_tracking,
        }
    }

    fn get_or_compile_msl_library(
        &self,
        preserve_invariance: bool,
        enable_logging: bool,
        source: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, Retained<NSError>> {
        let msl_version = self.shared.private_caps.msl_version;
        let key = MtlLibraryCache::key(source, msl_version, preserve_invariance, enable_logging);
        if let Some(library) = { self.library_cache.lock().get(key, source) } {
            return Ok(library);
        }
        // Compile outside the lock so concurrent pipeline compilations scale across threads.
        let library = compile_msl_library_with_invariance(
            &self.shared.device,
            msl_version,
            preserve_invariance,
            enable_logging,
            source,
        )?;
        Ok(self
            .library_cache
            .lock()
            .insert_or_get(key, source, library))
    }

    fn can_combine_vf(
        vertex_stage: &crate::ProgrammableStage<super::ShaderModule>,
        fragment_stage: &crate::ProgrammableStage<super::ShaderModule>,
    ) -> bool {
        if !core::ptr::eq(vertex_stage.module, fragment_stage.module)
            || vertex_stage.entry_point == fragment_stage.entry_point
            || !vertex_stage.constants.is_empty()
            || !fragment_stage.constants.is_empty()
            || vertex_stage.zero_initialize_workgroup_memory
                != fragment_stage.zero_initialize_workgroup_memory
        {
            return false;
        }
        let ShaderModuleSource::Naga(ref naga_shader) = vertex_stage.module.source else {
            return false;
        };
        if !naga_shader.module.overrides.is_empty() || naga_shader.module.entry_points.len() != 2 {
            return false;
        }
        let has_vs =
            naga_shader.module.entry_points.iter().any(|ep| {
                ep.stage == naga::ShaderStage::Vertex && ep.name == vertex_stage.entry_point
            });
        let has_fs = naga_shader.module.entry_points.iter().any(|ep| {
            ep.stage == naga::ShaderStage::Fragment && ep.name == fragment_stage.entry_point
        });
        has_vs && has_fs
    }

    fn load_vertex_fragment_combined(
        &self,
        vertex_stage: &crate::ProgrammableStage<super::ShaderModule>,
        fragment_stage: &crate::ProgrammableStage<super::ShaderModule>,
        vertex_buffer_mappings: &[naga::back::msl::VertexBufferMapping],
        layout: &super::PipelineLayout,
        primitive_class: MTLPrimitiveTopologyClass,
    ) -> Result<(CompiledShader, CompiledShader), crate::PipelineError> {
        let ShaderModuleSource::Naga(ref naga_shader) = vertex_stage.module.source else {
            unreachable!()
        };
        let stage_bits = wgt::ShaderStages::VERTEX | wgt::ShaderStages::FRAGMENT;
        let per_entry_point_map = naga::back::msl::EntryPointResourceMap::from([
            (
                vertex_stage.entry_point.to_owned(),
                layout.per_stage_map[naga::ShaderStage::Vertex].clone(),
            ),
            (
                fragment_stage.entry_point.to_owned(),
                layout.per_stage_map[naga::ShaderStage::Fragment].clone(),
            ),
        ]);
        let options = self.msl_options(
            vertex_stage.module.runtime_checks,
            vertex_stage.zero_initialize_workgroup_memory,
            per_entry_point_map,
        );
        let pipeline_options = naga::back::msl::PipelineOptions {
            entry_point: None,
            allow_and_force_point_size: matches!(primitive_class, MTLPrimitiveTopologyClass::Point),
            vertex_pulling_transform: true,
            vertex_buffer_mappings: vertex_buffer_mappings.to_vec(),
            binding_array_length_map: layout.binding_array_length_map.clone(),
        };

        let (source, info) = naga::back::msl::write_string(
            &naga_shader.module,
            &naga_shader.info,
            &options,
            &pipeline_options,
        )
        .map_err(|e| crate::PipelineError::Linkage(stage_bits, format!("MSL: {e:?}")))?;

        log::debug!(
            "Naga generated combined V+F shader for '{vs}' + '{fs}'\n{source}",
            vs = vertex_stage.entry_point,
            fs = fragment_stage.entry_point,
        );

        let library = self
            .get_or_compile_msl_library(
                true,
                self.shared.use_debug_printf.load(atomic::Ordering::Relaxed),
                &source,
            )
            .map_err(|err| {
                log::debug!("Naga generated shader:\n{source}");
                crate::PipelineError::Linkage(stage_bits, format!("Metal: {err}"))
            })?;

        let build_stage = |stage: &crate::ProgrammableStage<super::ShaderModule>,
                           naga_stage: naga::ShaderStage|
         -> Result<CompiledShader, crate::PipelineError> {
            let stage_bit = map_naga_stage(naga_stage);
            let ep_index = naga_shader
                .module
                .entry_points
                .iter()
                .position(|ep| ep.stage == naga_stage && ep.name == stage.entry_point)
                .ok_or(crate::PipelineError::EntryPoint(naga_stage))?;
            let ep = &naga_shader.module.entry_points[ep_index];
            let translated_ep_name = info.entry_point_names[ep_index]
                .as_ref()
                .map_err(|e| crate::PipelineError::Linkage(stage_bit, format!("{e}")))?;

            let wg_size = MTLSize {
                width: ep.workgroup_size[0] as _,
                height: ep.workgroup_size[1] as _,
                depth: ep.workgroup_size[2] as _,
            };
            let function = library
                .newFunctionWithName(&NSString::from_str(translated_ep_name))
                .ok_or_else(|| {
                    log::error!("Function '{translated_ep_name}' does not exist");
                    crate::PipelineError::EntryPoint(naga_stage)
                })?;

            let has_vertex_pulling =
                naga_stage == naga::ShaderStage::Vertex && !vertex_buffer_mappings.is_empty();
            let (wg_memory_sizes, sized_bindings, immutable_buffer_mask) = collect_stage_bindings(
                &naga_shader.module,
                &naga_shader.info,
                ep_index,
                &layout.per_stage_map[naga_stage],
                layout,
                has_vertex_pulling,
            );

            Ok(CompiledShader {
                library: library.clone(),
                function,
                wg_size,
                wg_memory_sizes,
                sized_bindings,
                immutable_buffer_mask,
            })
        };

        let vs = build_stage(vertex_stage, naga::ShaderStage::Vertex)?;
        let fs = build_stage(fragment_stage, naga::ShaderStage::Fragment)?;
        Ok((vs, fs))
    }

    fn load_shader(
        &self,
        stage: &crate::ProgrammableStage<super::ShaderModule>,
        vertex_buffer_mappings: &[naga::back::msl::VertexBufferMapping],
        layout: &super::PipelineLayout,
        primitive_class: MTLPrimitiveTopologyClass,
        naga_stage: naga::ShaderStage,
    ) -> Result<CompiledShader, crate::PipelineError> {
        match stage.module.source {
            ShaderModuleSource::Naga(ref naga_shader) => {
                let stage_bit = map_naga_stage(naga_stage);
                let (module, module_info) = if stage.constants.is_empty()
                    && naga_shader.module.overrides.is_empty()
                    && naga_shader.module.entry_points.len() <= 1
                {
                    (
                        Cow::Borrowed(&*naga_shader.module),
                        Cow::Borrowed(&naga_shader.info),
                    )
                } else {
                    naga::back::pipeline_constants::process_overrides(
                        &naga_shader.module,
                        &naga_shader.info,
                        Some((naga_stage, stage.entry_point)),
                        stage.constants,
                    )
                    .map_err(|e| {
                        crate::PipelineError::PipelineConstants(stage_bit, format!("MSL: {e:?}"))
                    })?
                };

                let ep_resources = &layout.per_stage_map[naga_stage];
                let options = self.msl_options(
                    stage.module.runtime_checks,
                    stage.zero_initialize_workgroup_memory,
                    naga::back::msl::EntryPointResourceMap::from([(
                        stage.entry_point.to_owned(),
                        ep_resources.clone(),
                    )]),
                );

                let pipeline_options = naga::back::msl::PipelineOptions {
                    entry_point: Some((naga_stage, stage.entry_point.to_owned())),
                    allow_and_force_point_size: match primitive_class {
                        MTLPrimitiveTopologyClass::Point => true,
                        _ => false,
                    },
                    vertex_pulling_transform: true,
                    vertex_buffer_mappings: vertex_buffer_mappings.to_vec(),
                    binding_array_length_map: layout.binding_array_length_map.clone(),
                };

                let (source, info) = naga::back::msl::write_string(
                    &module,
                    &module_info,
                    &options,
                    &pipeline_options,
                )
                .map_err(|e| crate::PipelineError::Linkage(stage_bit, format!("MSL: {e:?}")))?;

                log::debug!(
                    "Naga generated shader for entry point '{ep}' and stage {naga_stage:?}\n{source}",
                    ep = stage.entry_point,
                );

                let library = self
                    .get_or_compile_msl_library(
                        true,
                        self.shared.use_debug_printf.load(atomic::Ordering::Relaxed),
                        &source,
                    )
                    .map_err(|err| {
                        log::debug!("Naga generated shader:\n{source}");
                        crate::PipelineError::Linkage(stage_bit, format!("Metal: {err}"))
                    })?;

                let ep_index = module
                    .entry_points
                    .iter()
                    .position(|ep| ep.stage == naga_stage && ep.name == stage.entry_point)
                    .ok_or(crate::PipelineError::EntryPoint(naga_stage))?;
                let ep = &module.entry_points[ep_index];
                let translated_ep_name = info.entry_point_names[0]
                    .as_ref()
                    .map_err(|e| crate::PipelineError::Linkage(stage_bit, format!("{e}")))?;

                let wg_size = MTLSize {
                    width: ep.workgroup_size[0] as _,
                    height: ep.workgroup_size[1] as _,
                    depth: ep.workgroup_size[2] as _,
                };

                let function = library
                    .newFunctionWithName(&NSString::from_str(translated_ep_name))
                    .ok_or_else(|| {
                        log::error!("Function '{translated_ep_name}' does not exist");
                        crate::PipelineError::EntryPoint(naga_stage)
                    })?;

                let (wg_memory_sizes, sized_bindings, immutable_buffer_mask) =
                    collect_stage_bindings(
                        &module,
                        &module_info,
                        ep_index,
                        ep_resources,
                        layout,
                        !vertex_buffer_mappings.is_empty(),
                    );

                Ok(CompiledShader {
                    library,
                    function,
                    wg_size,
                    wg_memory_sizes,
                    sized_bindings,
                    immutable_buffer_mask,
                })
            }
            ShaderModuleSource::Passthrough(ref shader) => {
                let size = shader.num_workgroups[stage.entry_point];
                Ok(CompiledShader {
                    library: shader.library.clone(),
                    function: shader
                        .library
                        .newFunctionWithName(&NSString::from_str(stage.entry_point))
                        .ok_or(crate::PipelineError::EntryPoint(naga_stage))?,
                    wg_size: MTLSize {
                        width: size.0 as usize,
                        height: size.1 as usize,
                        depth: size.2 as usize,
                    },
                    wg_memory_sizes: vec![],
                    sized_bindings: vec![],
                    immutable_buffer_mask: 0,
                })
            }
        }
    }

    fn set_buffers_mutability(
        buffers: &MTLPipelineBufferDescriptorArray,
        mut immutable_mask: usize,
    ) {
        while immutable_mask != 0 {
            let slot = immutable_mask.trailing_zeros();
            immutable_mask ^= 1 << slot;
            unsafe { buffers.objectAtIndexedSubscript(slot as usize) }
                .setMutability(MTLMutability::Immutable);
        }
    }

    pub unsafe fn texture_from_raw(
        raw: Retained<ProtocolObject<dyn MTLTexture>>,
        format: wgt::TextureFormat,
        raw_type: MTLTextureType,
        array_layers: u32,
        mip_levels: u32,
        copy_size: crate::CopyExtent,
        drop_callback: Option<DropCallback>,
    ) -> super::Texture {
        super::Texture {
            raw,
            plane1: None,
            format,
            raw_type,
            array_layers,
            mip_levels,
            copy_size,
            _drop_guard: DropGuard::from_option(drop_callback),
        }
    }

    pub unsafe fn texture_from_raw_planar(
        planes: [Retained<ProtocolObject<dyn MTLTexture>>; 2],
        format: wgt::TextureFormat,
        raw_type: MTLTextureType,
        array_layers: u32,
        mip_levels: u32,
        copy_size: crate::CopyExtent,
        drop_callback: Option<DropCallback>,
    ) -> super::Texture {
        let [plane0, plane1] = planes;
        super::Texture {
            raw: plane0,
            plane1: Some(plane1),
            format,
            raw_type,
            array_layers,
            mip_levels,
            copy_size,
            _drop_guard: DropGuard::from_option(drop_callback),
        }
    }

    pub unsafe fn device_from_raw(
        raw: Retained<ProtocolObject<dyn MTLDevice>>,
        features: wgt::Features,
        limits: &wgt::Limits,
    ) -> super::Device {
        let capabilities_query = super::CapabilitiesQuery::new(&raw);
        // A device wrapped from a raw handle has no instance behind it, so no
        // instance flags apply.
        let shared =
            super::AdapterShared::new(raw, &capabilities_query, wgt::InstanceFlags::empty());
        let counters = Arc::<wgt::HalCounters>::default();
        let icb = super::icb::IcbContext::new(&shared, Arc::clone(&counters)).map(Arc::new);
        super::Device {
            shared: Arc::new(shared),
            features,
            counters,
            limits: limits.clone(),
            icb,
            library_cache: Default::default(),
        }
    }

    pub unsafe fn buffer_from_raw(raw: Retained<ProtocolObject<dyn MTLBuffer>>) -> super::Buffer {
        super::Buffer { raw }
    }

    pub fn raw_device(&self) -> &Retained<ProtocolObject<dyn MTLDevice>> {
        &self.shared.device
    }
}

impl crate::Device for super::Device {
    type A = super::Api;

    unsafe fn create_buffer(
        &self,
        desc: &crate::BufferDescriptor,
    ) -> DeviceResult<(super::Buffer, wgt::BufferAddress)> {
        let map_read = desc.usage.contains(wgt::BufferUses::MAP_READ);
        let map_write = desc.usage.contains(wgt::BufferUses::MAP_WRITE);

        let mut options = MTLResourceOptions::empty();
        options |= if map_read || map_write {
            // `crate::MemoryFlags::PREFER_COHERENT` is ignored here
            MTLResourceOptions::StorageModeShared
        } else {
            MTLResourceOptions::StorageModePrivate
        };
        options.set(MTLResourceOptions::CPUCacheModeWriteCombined, map_write);

        //TODO: HazardTrackingModeUntracked

        autoreleasepool(|_| {
            let raw = self
                .shared
                .device
                .newBufferWithLength_options(desc.size as usize, options)
                .ok_or(crate::DeviceError::OutOfMemory)?;
            if let Some(label) = desc.label {
                raw.setLabel(Some(&NSString::from_str(label)));
            }
            self.counters.buffers.add(1);
            Ok((super::Buffer { raw }, desc.size))
        })
    }
    unsafe fn destroy_buffer(&self, _buffer: super::Buffer) {
        self.counters.buffers.sub(1);
    }

    unsafe fn add_raw_buffer(&self, _buffer: &super::Buffer) {
        self.counters.buffers.add(1);
    }

    unsafe fn map_buffer(
        &self,
        buffer: &super::Buffer,
        range: crate::MemoryRange,
    ) -> DeviceResult<crate::BufferMapping> {
        let ptr = buffer.raw.contents().cast::<u8>();
        Ok(crate::BufferMapping {
            ptr: NonNull::new(unsafe { ptr.as_ptr().offset(range.start as isize) }).unwrap(),
            is_coherent: true,
        })
    }

    unsafe fn unmap_buffer(&self, _buffer: &super::Buffer) {}
    unsafe fn flush_mapped_ranges<I>(&self, _buffer: &super::Buffer, _ranges: I) {}
    unsafe fn invalidate_mapped_ranges<I>(&self, _buffer: &super::Buffer, _ranges: I) {}

    unsafe fn create_texture(
        &self,
        desc: &crate::TextureDescriptor,
    ) -> DeviceResult<super::Texture> {
        let raw_texture_with_format = |mtl_format,
                                       width,
                                       height|
         -> DeviceResult<
            Retained<ProtocolObject<dyn MTLTexture>>,
        > {
            autoreleasepool(|_| {
                let descriptor = MTLTextureDescriptor::new();

                let mtl_type = match desc.dimension {
                    wgt::TextureDimension::D1 => MTLTextureType::Type1D,
                    wgt::TextureDimension::D2 => {
                        if desc.sample_count > 1 {
                            unsafe { descriptor.setSampleCount(desc.sample_count as usize) };

                            if desc.size.depth_or_array_layers > 1 {
                                unsafe {
                                    descriptor
                                        .setArrayLength(desc.size.depth_or_array_layers as usize)
                                };
                                MTLTextureType::Type2DMultisampleArray
                            } else {
                                MTLTextureType::Type2DMultisample
                            }
                        } else if desc.size.depth_or_array_layers > 1 {
                            unsafe {
                                descriptor.setArrayLength(desc.size.depth_or_array_layers as usize)
                            };
                            MTLTextureType::Type2DArray
                        } else {
                            MTLTextureType::Type2D
                        }
                    }
                    wgt::TextureDimension::D3 => {
                        unsafe { descriptor.setDepth(desc.size.depth_or_array_layers as usize) };
                        MTLTextureType::Type3D
                    }
                };

                let mtl_storage_mode = if desc.usage.contains(wgt::TextureUses::TRANSIENT)
                    && self.shared.private_caps.supports_memoryless_storage
                {
                    MTLStorageMode::Memoryless
                } else if IS_WATCHOS_ILP32 {
                    // The AGXMetalS4 driver (A13/S6 GPU) crashes in
                    // copyFromTexture:toBuffer: on Private textures — null deref at
                    // offset 0x50 in the driver's internal texture state. Use Shared
                    // storage which works correctly on Apple's unified memory
                    // architecture and matches what native Swift Metal code uses on
                    // these devices.
                    MTLStorageMode::Shared
                } else {
                    MTLStorageMode::Private
                };

                descriptor.setTextureType(mtl_type);
                unsafe { descriptor.setWidth(width) };
                unsafe { descriptor.setHeight(height) };
                unsafe { descriptor.setMipmapLevelCount(desc.mip_level_count as usize) };
                descriptor.setPixelFormat(mtl_format);
                descriptor.setUsage(conv::map_texture_usage(desc.format, desc.usage));
                descriptor.setStorageMode(mtl_storage_mode);

                let raw = self
                    .shared
                    .device
                    .newTextureWithDescriptor(&descriptor)
                    .ok_or(crate::DeviceError::OutOfMemory)?;
                if let Some(label) = desc.label {
                    raw.setLabel(Some(&NSString::from_str(label)));
                }

                Ok(raw)
            })
        };

        let (width, height) = (desc.size.width as usize, desc.size.height as usize);

        if let Some(planes) = desc.format.planes() {
            assert_eq!(planes, 2);
        }

        let (raw, plane1) = if let Some(2) = desc.format.planes() {
            let format0 = desc
                .format
                .aspect_specific_format(wgt::TextureAspect::Plane0)
                .unwrap();
            let mtl_format0 = self.shared.private_texture_format_caps.map_format(format0);
            let raw0 = raw_texture_with_format(mtl_format0, width, height)?;

            let format1 = desc
                .format
                .aspect_specific_format(wgt::TextureAspect::Plane1)
                .unwrap();
            let mtl_format1 = self.shared.private_texture_format_caps.map_format(format1);
            let raw1 = raw_texture_with_format(mtl_format1, width / 2, height / 2)?;

            (raw0, Some(raw1))
        } else {
            let mtl_format = self
                .shared
                .private_texture_format_caps
                .map_format(desc.format);

            let raw = raw_texture_with_format(mtl_format, width, height)?;

            (raw, None)
        };

        self.counters.textures.add(1);
        let raw_type = raw.textureType();

        Ok(super::Texture {
            raw,
            plane1,
            format: desc.format,
            raw_type,
            mip_levels: desc.mip_level_count,
            array_layers: desc.array_layer_count(),
            copy_size: desc.copy_extent(),
            _drop_guard: None,
        })
    }

    unsafe fn destroy_texture(&self, _texture: super::Texture) {
        self.counters.textures.sub(1);
    }

    unsafe fn add_raw_texture(&self, _texture: &super::Texture) {
        self.counters.textures.add(1);
    }

    unsafe fn create_texture_view(
        &self,
        texture: &super::Texture,
        desc: &crate::TextureViewDescriptor,
    ) -> DeviceResult<super::TextureView> {
        let raw_type = if texture.raw_type == MTLTextureType::Type2DMultisample
            || texture.raw_type == MTLTextureType::Type2DMultisampleArray
        {
            texture.raw_type
        } else {
            conv::map_texture_view_dimension(desc.dimension)
        };

        let aspects = crate::FormatAspects::new(texture.format, desc.range.aspect);

        let raw_format = self
            .shared
            .private_texture_format_caps
            .map_view_format(desc.format, aspects);

        let raw_source = if texture.format.is_multi_planar_format() {
            texture.raw_plane(aspects)
        } else {
            &texture.raw
        };

        let texture_or_plane_format = if texture.format.is_multi_planar_format() {
            texture
                .format
                .aspect_specific_format(desc.range.aspect)
                .unwrap()
        } else {
            texture.format
        };

        let format_equal = raw_format
            == self
                .shared
                .private_texture_format_caps
                .map_format(texture_or_plane_format);
        let type_equal = raw_type == texture.raw_type;
        let range_full_resource =
            desc.range
                .is_full_resource(desc.format, texture.mip_levels, texture.array_layers);

        const R001_SWIZZLE: wgt::TextureComponentSwizzle = wgt::TextureComponentSwizzle {
            r: wgt::ComponentSwizzle::R,
            g: wgt::ComponentSwizzle::Zero,
            b: wgt::ComponentSwizzle::Zero,
            a: wgt::ComponentSwizzle::One,
        };
        let swizzle = 'b: {
            if !self.shared.private_caps.texture_component_swizzle {
                break 'b None;
            }
            if texture.format.is_depth_stencil_format() {
                // Use r001 swizzle to make g,b,a channels well-defined.
                break 'b Some(R001_SWIZZLE.compose(desc.swizzle));
            }
            if desc.swizzle != wgt::TextureComponentSwizzle::default() {
                break 'b Some(desc.swizzle);
            }
            None
        }
        .map(conv::map_texture_component_swizzle);
        let has_shader_usage = raw_source
            .usage()
            .intersects(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
        let needs_texture_view = 'b: {
            if !format_equal {
                break 'b true;
            }
            // Some images are marked as framebuffer-only, and we can't create aliases of them.
            // Also helps working around Metal bugs with aliased array textures.
            if !has_shader_usage {
                break 'b false;
            }
            // Subresource doesn't need a texture view as we use `setLevel` and `setSlice` of `MTLRenderPassDescriptor`.
            if !type_equal || !range_full_resource || swizzle.is_some() {
                break 'b true;
            }
            false
        };

        let raw = if !needs_texture_view {
            raw_source.to_owned()
        } else {
            let mip_level_count = desc
                .range
                .mip_level_count
                .unwrap_or(texture.mip_levels - desc.range.base_mip_level);
            let array_layer_count = desc
                .range
                .array_layer_count
                .unwrap_or(texture.array_layers - desc.range.base_array_layer);

            autoreleasepool(|_| -> Result<_, crate::DeviceError> {
                let level_range = NSRange {
                    location: desc.range.base_mip_level as _,
                    length: mip_level_count as _,
                };
                let slice_range = NSRange {
                    location: desc.range.base_array_layer as _,
                    length: array_layer_count as _,
                };
                let raw_result = unsafe {
                    if let Some(swizzle) = swizzle {
                        raw_source.newTextureViewWithPixelFormat_textureType_levels_slices_swizzle(
                            raw_format,
                            raw_type,
                            level_range,
                            slice_range,
                            swizzle,
                        )
                    } else {
                        raw_source.newTextureViewWithPixelFormat_textureType_levels_slices(
                            raw_format,
                            raw_type,
                            level_range,
                            slice_range,
                        )
                    }
                };
                let raw = raw_result.ok_or_else(|| {
                    // Metal refuses some views of memoryless textures. Ideally such cases
                    // would be rejected by `wpgu-core` validation, but at least until that
                    // is implemented, we log a verbose error message.
                    // Related: <https://github.com/gpuweb/gpuweb/issues/6876>.
                    let storage_mode = raw_source.storageMode();
                    let memoryless = if storage_mode == MTLStorageMode::Memoryless {
                        "This may be because the texture is memoryless (has TRANSIENT_ATTACHMENT usage). "
                    } else {
                        ""
                    };
                    log::error!(
                        "Error creating Metal texture view. {memoryless}\
                         Texture: {:?}, {:?}, {}x{}x{}, {} mip level(s), \
                         {} array layer(s), Metal usage {:?}, storage mode {:?}. \
                         Requested view: {:?}. \
                         Metal arguments: pixel format {:?}, texture type {:?}, \
                         levels {}..{}, slices {}..{}.",
                        texture.format,
                        texture.raw_type,
                        texture.copy_size.width,
                        texture.copy_size.height,
                        texture.copy_size.depth,
                        texture.mip_levels,
                        texture.array_layers,
                        raw_source.usage(),
                        storage_mode,
                        desc,
                        raw_format,
                        raw_type,
                        level_range.location,
                        level_range.location + level_range.length,
                        slice_range.location,
                        slice_range.location + slice_range.length,
                    );
                    crate::DeviceError::Unexpected
                })?;
                if let Some(label) = desc.label {
                    raw.setLabel(Some(&NSString::from_str(label)));
                }
                Ok(raw)
            })?
        };

        self.counters.texture_views.add(1);

        Ok(super::TextureView {
            // Texture view with swizzle isn't renderable but depth-stencil texture view uses r001 swizzle.
            // This is a problem if depth-stencil texture has both `RENDER_ATTACHMENT` and `TEXTURE_BINDING`,
            // so if the formats match, we use the original texture + `setLevel` and `setSlice` of `MTLRenderPassDescriptor`
            // to avoid using the r001 view.
            attachment: if format_equal {
                AttachmentInfo {
                    texture: raw_source.clone(),
                    base_mip_level: desc.range.base_mip_level,
                    base_array_layer: desc.range.base_array_layer,
                }
            } else {
                AttachmentInfo {
                    texture: raw.clone(),
                    base_mip_level: 0,
                    base_array_layer: 0,
                }
            },
            raw,
            aspects,
        })
    }

    unsafe fn destroy_texture_view(&self, _view: super::TextureView) {
        self.counters.texture_views.sub(1);
    }

    unsafe fn create_sampler(
        &self,
        desc: &crate::SamplerDescriptor,
    ) -> DeviceResult<super::Sampler> {
        autoreleasepool(|_| {
            let descriptor = MTLSamplerDescriptor::new();

            descriptor.setMinFilter(conv::map_filter_mode(desc.min_filter));
            descriptor.setMagFilter(conv::map_filter_mode(desc.mag_filter));
            descriptor.setMipFilter(match desc.mipmap_filter {
                wgt::MipmapFilterMode::Nearest if desc.lod_clamp == (0.0..0.0) => {
                    MTLSamplerMipFilter::NotMipmapped
                }
                wgt::MipmapFilterMode::Nearest => MTLSamplerMipFilter::Nearest,
                wgt::MipmapFilterMode::Linear => MTLSamplerMipFilter::Linear,
            });

            let [s, t, r] = desc.address_modes;
            descriptor.setSAddressMode(conv::map_address_mode(s));
            descriptor.setTAddressMode(conv::map_address_mode(t));
            descriptor.setRAddressMode(conv::map_address_mode(r));

            // Anisotropy is always supported on mac up to 16x
            descriptor.setMaxAnisotropy(desc.anisotropy_clamp as _);

            descriptor.setLodMinClamp(desc.lod_clamp.start);
            descriptor.setLodMaxClamp(desc.lod_clamp.end);

            if let Some(fun) = desc.compare {
                descriptor.setCompareFunction(conv::map_compare_function(fun));
            }

            if let Some(border_color) = desc.border_color {
                if let wgt::SamplerBorderColor::Zero = border_color {
                    if s == wgt::AddressMode::ClampToBorder {
                        descriptor.setSAddressMode(MTLSamplerAddressMode::ClampToZero);
                    }

                    if t == wgt::AddressMode::ClampToBorder {
                        descriptor.setTAddressMode(MTLSamplerAddressMode::ClampToZero);
                    }

                    if r == wgt::AddressMode::ClampToBorder {
                        descriptor.setRAddressMode(MTLSamplerAddressMode::ClampToZero);
                    }
                } else {
                    descriptor.setBorderColor(conv::map_border_color(border_color));
                }
            }

            if let Some(label) = desc.label {
                descriptor.setLabel(Some(&NSString::from_str(label)));
            }
            if self.features.contains(wgt::Features::TEXTURE_BINDING_ARRAY) {
                descriptor.setSupportArgumentBuffers(true);
            }
            let raw = self
                .shared
                .device
                .newSamplerStateWithDescriptor(&descriptor)
                .unwrap();

            self.counters.samplers.add(1);

            Ok(super::Sampler { raw })
        })
    }
    unsafe fn destroy_sampler(&self, _sampler: super::Sampler) {
        self.counters.samplers.sub(1);
    }

    unsafe fn create_command_encoder(
        &self,
        desc: &crate::CommandEncoderDescriptor<super::Queue>,
    ) -> Result<super::CommandEncoder, crate::DeviceError> {
        self.counters.command_encoders.add(1);
        Ok(super::CommandEncoder {
            shared: Arc::clone(&self.shared),
            queue_shared: Arc::clone(&desc.queue.shared),
            raw_cmd_buf: None,
            state: super::CommandState::default(),
            temp: super::Temp::default(),
            counters: Arc::clone(&self.counters),
            deferred_multi_draws: Vec::new(),
            deferred_multi_draw_resources: Vec::new(),
            icb: self.icb.clone(),
        })
    }

    unsafe fn create_bind_group_layout(
        &self,
        desc: &crate::BindGroupLayoutDescriptor,
    ) -> DeviceResult<super::BindGroupLayout> {
        self.counters.bind_group_layouts.add(1);

        Ok(super::BindGroupLayout {
            entries: Arc::from(desc.entries),
        })
    }

    unsafe fn destroy_bind_group_layout(&self, _bg_layout: super::BindGroupLayout) {
        self.counters.bind_group_layouts.sub(1);
    }

    unsafe fn create_pipeline_layout(
        &self,
        desc: &crate::PipelineLayoutDescriptor<super::BindGroupLayout>,
    ) -> DeviceResult<super::PipelineLayout> {
        #[derive(Debug)]
        struct StageInfo {
            stage: naga::ShaderStage,
            counters: super::ResourceData<super::ResourceIndex>,
            pc_buffer: Option<super::ResourceIndex>,
            pc_limit: u32,
            sizes_buffer: Option<super::ResourceIndex>,
            need_sizes_buffer: bool,
            resources: naga::back::msl::BindingMap,
        }

        let mut stage_data = super::NAGA_STAGES.map(|stage| StageInfo {
            stage,
            counters: super::ResourceData::default(),
            pc_buffer: None,
            pc_limit: 0,
            sizes_buffer: None,
            need_sizes_buffer: false,
            resources: Default::default(),
        });
        let mut bind_group_infos = [const { None }; crate::MAX_BIND_GROUPS];
        let mut binding_array_length_map = naga::FastHashMap::default();

        // First, place the immediates
        for info in stage_data.iter_mut() {
            info.pc_limit = desc.immediate_size;

            // handle the immediate data buffer assignment and shader overrides
            if info.pc_limit != 0 {
                info.pc_buffer = Some(info.counters.buffers);
                info.counters.buffers += 1;
            }
        }

        // Second, place the described resources
        for (group_index, bgl) in desc.bind_group_layouts.iter().enumerate() {
            let Some(bgl) = bgl else {
                continue;
            };

            // remember where the resources for this set start at each shader stage
            let base_resource_indices = stage_data.map_ref(|info| info.counters.clone());

            for entry in bgl.entries.iter() {
                let br = naga::ResourceBinding {
                    group: group_index as u32,
                    binding: entry.binding,
                };
                if let Some(count) = entry.count {
                    if matches!(
                        entry.ty,
                        wgt::BindingType::Buffer {
                            ty: wgt::BufferBindingType::Storage { .. },
                            ..
                        }
                    ) {
                        binding_array_length_map.insert(br, count.get());
                    }
                }

                if let wgt::BindingType::Buffer {
                    ty: wgt::BufferBindingType::Storage { .. },
                    ..
                } = entry.ty
                {
                    for info in stage_data.iter_mut() {
                        if entry.visibility.contains(map_naga_stage(info.stage)) {
                            info.need_sizes_buffer = true;
                        }
                    }
                }

                for info in stage_data.iter_mut() {
                    if !entry.visibility.contains(map_naga_stage(info.stage)) {
                        continue;
                    }

                    let mut target = naga::back::msl::BindTarget::default();
                    // Bindless path
                    if let Some(_) = entry.count {
                        target.buffer = Some(info.counters.buffers as _);
                        info.counters.buffers += 1;
                    } else {
                        match entry.ty {
                            wgt::BindingType::Buffer { ty, .. } => {
                                target.buffer = Some(info.counters.buffers as _);
                                info.counters.buffers += 1;
                                if let wgt::BufferBindingType::Storage { read_only } = ty {
                                    target.mutable = !read_only;
                                }
                            }
                            wgt::BindingType::Sampler { .. } => {
                                target.sampler =
                                    Some(naga::back::msl::BindSamplerTarget::Resource(
                                        info.counters.samplers as _,
                                    ));
                                info.counters.samplers += 1;
                            }
                            wgt::BindingType::Texture { .. } => {
                                target.texture = Some(info.counters.textures as _);
                                info.counters.textures += 1;
                            }
                            wgt::BindingType::StorageTexture { access, .. } => {
                                target.texture = Some(info.counters.textures as _);
                                info.counters.textures += 1;
                                target.mutable = match access {
                                    wgt::StorageTextureAccess::ReadOnly => false,
                                    wgt::StorageTextureAccess::WriteOnly => true,
                                    wgt::StorageTextureAccess::ReadWrite => true,
                                    wgt::StorageTextureAccess::Atomic => true,
                                };
                            }
                            wgt::BindingType::AccelerationStructure { .. } => {
                                target.buffer = Some(info.counters.buffers as _);
                                info.counters.buffers += 1;
                            }
                            wgt::BindingType::ExternalTexture => {
                                target.external_texture =
                                    Some(naga::back::msl::BindExternalTextureTarget {
                                        planes: [
                                            info.counters.textures as _,
                                            (info.counters.textures + 1) as _,
                                            (info.counters.textures + 2) as _,
                                        ],
                                        params: info.counters.buffers as _,
                                    });
                                info.counters.textures += 3;
                                info.counters.buffers += 1;
                            }
                        }
                    }

                    info.resources.insert(br, target);
                }
            }

            bind_group_infos[group_index] = Some(super::BindGroupLayoutInfo {
                base_resource_indices,
            });
        }

        // Finally, make sure we fit the limits
        for info in stage_data.iter_mut() {
            if info.need_sizes_buffer || info.stage == naga::ShaderStage::Vertex {
                // Set aside space for the sizes_buffer, which is required
                // for variable-length buffers, or to support vertex pulling.
                info.sizes_buffer = Some(info.counters.buffers);
                info.counters.buffers += 1;
            }
        }

        let immediates_infos = stage_data.map_ref(|info| {
            info.pc_buffer.map(|buffer_index| super::ImmediateDataInfo {
                count: info.pc_limit,
                buffer_index,
            })
        });

        let per_stage_map = stage_data.map(|info| naga::back::msl::EntryPointResources {
            immediates_buffer: info
                .pc_buffer
                .map(|buffer_index| buffer_index as naga::back::msl::Slot),
            sizes_buffer: info
                .sizes_buffer
                .map(|buffer_index| buffer_index as naga::back::msl::Slot),
            resources: info.resources,
        });

        self.counters.pipeline_layouts.add(1);

        Ok(super::PipelineLayout {
            bind_group_infos,
            immediates_infos,
            total_immediates: desc.immediate_size,
            per_stage_map,
            binding_array_length_map,
        })
    }

    unsafe fn destroy_pipeline_layout(&self, _pipeline_layout: super::PipelineLayout) {
        self.counters.pipeline_layouts.sub(1);
    }

    unsafe fn create_bind_group(
        &self,
        desc: &crate::BindGroupDescriptor<
            super::BindGroupLayout,
            super::Buffer,
            super::Sampler,
            super::TextureView,
            super::AccelerationStructure,
        >,
    ) -> DeviceResult<super::BindGroup> {
        autoreleasepool(|_| {
            let mut bg = super::BindGroup::default();
            for (&stage, counter) in super::NAGA_STAGES.iter().zip(bg.counters.iter_mut()) {
                let stage_bit = map_naga_stage(stage);
                let mut dynamic_offsets_count = 0u32;
                let layout_and_entry_iter = desc.entries.iter().map(|entry| {
                    let layout = desc
                        .layout
                        .entries
                        .iter()
                        .find(|layout_entry| layout_entry.binding == entry.binding)
                        .expect("internal error: no layout entry found with binding slot");
                    (entry, layout)
                });
                for (entry, layout) in layout_and_entry_iter {
                    // Bindless path
                    if layout.count.is_some() {
                        if !layout.visibility.contains(stage_bit) {
                            continue;
                        }

                        let count = entry.count;

                        let stages = conv::map_render_stages(layout.visibility);
                        let uses = conv::map_resource_usage(&layout.ty);

                        // Create argument buffer for this array
                        let argument_buffer = self
                            .shared
                            .device
                            .newBufferWithLength_options(
                                8 * count as usize,
                                MTLResourceOptions::HazardTrackingModeUntracked
                                    | MTLResourceOptions::StorageModeShared,
                            )
                            .unwrap();

                        let mut array_element_sizes = Vec::new();
                        match layout.ty {
                            wgt::BindingType::Texture { .. }
                            | wgt::BindingType::StorageTexture { .. } => {
                                let resource_ids =
                                    bindless_id_table_mut(argument_buffer.as_ref(), count);
                                let start = entry.resource_index as usize;
                                let end = start + count as usize;
                                let textures = &desc.textures[start..end];

                                for (idx, tex) in textures.iter().enumerate() {
                                    resource_ids[idx] = tex.view.raw.gpuResourceID();

                                    let use_info = bg
                                        .resources_to_use
                                        .entry(tex.view.as_raw().cast())
                                        .or_default();
                                    use_info.stages |= stages;
                                    use_info.uses |= uses;
                                    use_info.visible_in_compute |=
                                        layout.visibility.contains(wgt::ShaderStages::COMPUTE);
                                }
                            }
                            wgt::BindingType::Sampler { .. } => {
                                let resource_ids =
                                    bindless_id_table_mut(argument_buffer.as_ref(), count);
                                let start = entry.resource_index as usize;
                                let end = start + count as usize;
                                let samplers = &desc.samplers[start..end];

                                for (idx, &sampler) in samplers.iter().enumerate() {
                                    resource_ids[idx] = sampler.raw.gpuResourceID();
                                    // Samplers aren't resources like buffers and textures, so don't
                                    // need to be passed to useResource
                                }
                            }
                            wgt::BindingType::Buffer { ty, .. } => {
                                let start = entry.resource_index as usize;
                                let end = start + count as usize;
                                let buffers = &desc.buffers[start..end];
                                let pointers = argument_buffer.contents().cast::<u64>();
                                for (idx, source) in buffers.iter().enumerate() {
                                    let addr = source.buffer.raw.gpuAddress() + source.offset;
                                    unsafe {
                                        pointers.add(idx).write(addr);
                                    }

                                    if let wgt::BufferBindingType::Storage { .. } = ty {
                                        array_element_sizes.push((idx as u32, source.size));
                                    }

                                    let use_info = bg
                                        .resources_to_use
                                        .entry(source.buffer.as_raw().cast())
                                        .or_default();
                                    use_info.stages |= stages;
                                    use_info.uses |= uses;
                                    use_info.visible_in_compute |=
                                        layout.visibility.contains(wgt::ShaderStages::COMPUTE);
                                }
                            }
                            wgt::BindingType::AccelerationStructure { .. } => {
                                let resource_ids =
                                    bindless_id_table_mut(argument_buffer.as_ref(), count);
                                let start = entry.resource_index as usize;
                                let end = start + count as usize;
                                let acceleration_structures =
                                    &desc.acceleration_structures[start..end];

                                for (idx, &acceleration_structure) in
                                    acceleration_structures.iter().enumerate()
                                {
                                    resource_ids[idx] = acceleration_structure.raw.gpuResourceID();

                                    let use_info = bg
                                        .resources_to_use
                                        .entry(acceleration_structure.as_raw().cast())
                                        .or_default();
                                    use_info.stages |= stages;
                                    use_info.uses |= uses;
                                    use_info.visible_in_compute |=
                                        layout.visibility.contains(wgt::ShaderStages::COMPUTE);
                                }
                            }
                            _ => {
                                unimplemented!();
                            }
                        }

                        if matches!(
                            layout.ty,
                            wgt::BindingType::Buffer {
                                ty: wgt::BufferBindingType::Storage { .. },
                                ..
                            }
                        ) {
                            bg.buffers
                                .push(super::BufferLikeResource::StorageBindingArray {
                                    ptr: NonNull::from(&*argument_buffer),
                                    array_element_sizes,
                                    binding_location: layout.binding,
                                });
                        } else {
                            bg.buffers.push(super::BufferLikeResource::Buffer {
                                ptr: NonNull::from(&*argument_buffer),
                                offset: 0,
                                dynamic_index: None,
                                binding_size: None,
                                binding_location: layout.binding,
                            });
                        }
                        counter.buffers += 1;

                        bg.argument_buffers.push(argument_buffer)
                    }
                    // Bindfull path
                    else {
                        if let wgt::BindingType::Buffer {
                            has_dynamic_offset: true,
                            ..
                        } = layout.ty
                        {
                            dynamic_offsets_count += 1;
                        }
                        if !layout.visibility.contains(stage_bit) {
                            continue;
                        }
                        match layout.ty {
                            wgt::BindingType::Buffer {
                                ty,
                                has_dynamic_offset,
                                ..
                            } => {
                                let start = entry.resource_index as usize;
                                let end = start + 1;
                                bg.buffers
                                    .extend(desc.buffers[start..end].iter().map(|source| {
                                        let binding_size = match ty {
                                            wgt::BufferBindingType::Storage { .. } => {
                                                Some(source.size)
                                            }
                                            _ => None,
                                        };
                                        super::BufferLikeResource::Buffer {
                                            ptr: source.buffer.as_raw(),
                                            offset: source.offset,
                                            dynamic_index: if has_dynamic_offset {
                                                Some(dynamic_offsets_count - 1)
                                            } else {
                                                None
                                            },
                                            binding_size,
                                            binding_location: layout.binding,
                                        }
                                    }));
                                counter.buffers += 1;
                            }
                            wgt::BindingType::Sampler { .. } => {
                                let start = entry.resource_index as usize;
                                let end = start + 1;
                                bg.samplers.extend(
                                    desc.samplers[start..end].iter().map(|samp| samp.as_raw()),
                                );
                                counter.samplers += 1;
                            }
                            wgt::BindingType::Texture { .. }
                            | wgt::BindingType::StorageTexture { .. } => {
                                let start = entry.resource_index as usize;
                                let end = start + 1;
                                bg.textures.extend(
                                    desc.textures[start..end]
                                        .iter()
                                        .map(|tex| tex.view.as_raw()),
                                );
                                counter.textures += 1;
                            }
                            wgt::BindingType::AccelerationStructure { .. } => {
                                let start = entry.resource_index as usize;
                                let end = start + 1;
                                bg.buffers.extend(
                                    desc.acceleration_structures[start..end].iter().map(
                                        |acceleration_structure| {
                                            super::BufferLikeResource::AccelerationStructure(
                                                acceleration_structure.as_raw(),
                                            )
                                        },
                                    ),
                                );
                                counter.buffers += 1;
                            }
                            wgt::BindingType::ExternalTexture => {
                                // We don't yet support binding arrays of external textures.
                                // https://github.com/gfx-rs/wgpu/issues/8027
                                assert_eq!(entry.count, 1);
                                let external_texture =
                                    &desc.external_textures[entry.resource_index as usize];
                                bg.textures.extend(
                                    external_texture
                                        .planes
                                        .iter()
                                        .map(|plane| plane.view.as_raw()),
                                );
                                bg.buffers.push(super::BufferLikeResource::Buffer {
                                    ptr: external_texture.params.buffer.as_raw(),
                                    offset: external_texture.params.offset,
                                    dynamic_index: None,
                                    binding_size: None,
                                    binding_location: layout.binding,
                                });
                                counter.textures += 3;
                                counter.buffers += 1;
                            }
                        }
                    }
                }
            }

            self.counters.bind_groups.add(1);

            Ok(bg)
        })
    }

    unsafe fn destroy_bind_group(&self, _group: super::BindGroup) {
        self.counters.bind_groups.sub(1);
    }

    unsafe fn create_shader_module(
        &self,
        desc: &crate::ShaderModuleDescriptor,
        shader: crate::ShaderInput,
    ) -> Result<super::ShaderModule, crate::ShaderError> {
        self.counters.shader_modules.add(1);

        match shader {
            crate::ShaderInput::Naga(naga) => Ok(super::ShaderModule {
                source: ShaderModuleSource::Naga(naga),
                runtime_checks: desc.runtime_checks,
            }),
            crate::ShaderInput::MetalLib {
                file,
                num_workgroups,
            } => {
                // SAFETY: this creates a reference to `file` that is dropped before `file` is dropped.
                let library = super::library_from_metallib::new_library_from_metallib_bytes(
                    &self.shared.device,
                    file,
                )
                .map_err(|e| crate::ShaderError::Compilation(format!("Metallib: {e:?}")))?;
                Ok(super::ShaderModule {
                    source: ShaderModuleSource::Passthrough(PassthroughShader {
                        library,
                        num_workgroups,
                    }),
                    // This goes unused for passthrough shaders
                    runtime_checks: wgt::ShaderRuntimeChecks::unchecked(),
                })
            }
            crate::ShaderInput::Msl {
                shader: source,
                num_workgroups,
            } => {
                let options = MTLCompileOptions::new();
                options.setLanguageVersion(self.shared.private_caps.msl_version);
                // Obtain the device from shared
                let device = &self.shared.device;
                let library = device
                    .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
                    .map_err(|e| crate::ShaderError::Compilation(format!("MSL: {e:?}")))?;

                Ok(super::ShaderModule {
                    source: ShaderModuleSource::Passthrough(PassthroughShader {
                        library,
                        num_workgroups,
                    }),
                    runtime_checks: desc.runtime_checks,
                })
            }
            crate::ShaderInput::SpirV(_)
            | crate::ShaderInput::Dxil { .. }
            | crate::ShaderInput::Hlsl { .. }
            | crate::ShaderInput::Glsl { .. } => unreachable!(),
        }
    }

    unsafe fn destroy_shader_module(&self, _module: super::ShaderModule) {
        self.counters.shader_modules.sub(1);
    }

    unsafe fn create_render_pipeline(
        &self,
        desc: &crate::RenderPipelineDescriptor<
            super::PipelineLayout,
            super::ShaderModule,
            super::PipelineCache,
        >,
    ) -> Result<super::RenderPipeline, crate::PipelineError> {
        autoreleasepool(|_| {
            enum MetalGenericRenderPipelineDescriptor {
                Standard(Retained<MTLRenderPipelineDescriptor>),
                Mesh(Retained<MTLMeshRenderPipelineDescriptor>),
            }
            macro_rules! descriptor_fn {
                ($descriptor:ident . $method:ident $( ( $($args:expr),* ) )? ) => {
                    match $descriptor {
                        MetalGenericRenderPipelineDescriptor::Standard(ref inner) => inner.$method$(($($args),*))?,
                        MetalGenericRenderPipelineDescriptor::Mesh(ref inner) => inner.$method$(($($args),*))?,
                    }
                };
            }
            #[allow(non_snake_case)]
            impl MetalGenericRenderPipelineDescriptor {
                unsafe fn setFragmentFunction(
                    &self,
                    function: Option<&ProtocolObject<dyn MTLFunction>>,
                ) {
                    unsafe { descriptor_fn!(self.setFragmentFunction(function)) };
                }
                fn fragmentBuffers(&self) -> Retained<MTLPipelineBufferDescriptorArray> {
                    descriptor_fn!(self.fragmentBuffers())
                }
                fn setDepthAttachmentPixelFormat(&self, pixel_format: MTLPixelFormat) {
                    descriptor_fn!(self.setDepthAttachmentPixelFormat(pixel_format));
                }
                fn colorAttachments(
                    &self,
                ) -> Retained<MTLRenderPipelineColorAttachmentDescriptorArray> {
                    descriptor_fn!(self.colorAttachments())
                }
                fn setStencilAttachmentPixelFormat(&self, pixel_format: MTLPixelFormat) {
                    descriptor_fn!(self.setStencilAttachmentPixelFormat(pixel_format));
                }
                fn setAlphaToCoverageEnabled(&self, enabled: bool) {
                    descriptor_fn!(self.setAlphaToCoverageEnabled(enabled));
                }
                fn setLabel(&self, label: Option<&NSString>) {
                    descriptor_fn!(self.setLabel(label));
                }
                fn setSupportIndirectCommandBuffers(&self, enabled: bool) {
                    descriptor_fn!(self.setSupportIndirectCommandBuffers(enabled));
                }
                unsafe fn setMaxVertexAmplificationCount(&self, count: NSUInteger) {
                    unsafe { descriptor_fn!(self.setMaxVertexAmplificationCount(count)) }
                }
            }

            // https://developer.apple.com/documentation/metal/mtlpipelinebufferdescriptor/mutability
            // Disabled on watchOS ILP32: the AGXMetalS4 driver exhibits instability
            // when mutability hints are combined with Shared storage mode textures.
            // Conservative disable until broader device coverage.
            let supports_mutability = !IS_WATCHOS_ILP32
                && available!(macos = 10.13, ios = 11.0, tvos = 11.0, visionos = 1.0);

            let (primitive_class, raw_primitive_type) =
                conv::map_primitive_topology(desc.primitive.topology);

            let vs_info;
            let ts_info;
            let ms_info;
            let mut combined_fs = None;

            // Create the pipeline descriptor and do vertex/mesh pipeline specific setup
            let descriptor = match desc.vertex_processor {
                crate::VertexProcessor::Standard {
                    vertex_buffers,
                    ref vertex_stage,
                } => {
                    // Vertex pipeline specific setup

                    let descriptor = MTLRenderPipelineDescriptor::new();
                    ts_info = None;
                    ms_info = None;

                    // Collect vertex buffer mappings
                    let mut vertex_buffer_mappings =
                        Vec::<naga::back::msl::VertexBufferMapping>::new();
                    for (i, vbl) in vertex_buffers.iter().enumerate() {
                        let Some(vbl) = vbl else {
                            continue;
                        };
                        let mut attributes = Vec::<naga::back::msl::AttributeMapping>::new();
                        for attribute in vbl.attributes.iter() {
                            attributes.push(naga::back::msl::AttributeMapping {
                                shader_location: attribute.shader_location,
                                offset: attribute.offset as u32,
                                format: convert_vertex_format_to_naga(attribute.format),
                            });
                        }

                        let mapping = naga::back::msl::VertexBufferMapping {
                            id: MAX_BUFFERS - 1 - i as u32,
                            stride: if vbl.array_stride > 0 {
                                vbl.array_stride.try_into().unwrap()
                            } else {
                                vbl.attributes
                                    .iter()
                                    .map(|attribute| attribute.offset + attribute.format.size())
                                    .max()
                                    .unwrap_or(0)
                                    .try_into()
                                    .unwrap()
                            },
                            step_mode: match (vbl.array_stride == 0, vbl.step_mode) {
                                (true, _) => naga::back::msl::VertexBufferStepMode::Constant,
                                (false, wgt::VertexStepMode::Vertex) => {
                                    naga::back::msl::VertexBufferStepMode::ByVertex
                                }
                                (false, wgt::VertexStepMode::Instance) => {
                                    naga::back::msl::VertexBufferStepMode::ByInstance
                                }
                            },
                            attributes,
                        };
                        vertex_buffer_mappings.push(mapping);
                    }

                    // Setup vertex (and combined fragment when eligible) shader
                    {
                        let combined = match desc.fragment_stage {
                            Some(ref fragment_stage)
                                if Self::can_combine_vf(vertex_stage, fragment_stage) =>
                            {
                                let (vs, fs) = self.load_vertex_fragment_combined(
                                    vertex_stage,
                                    fragment_stage,
                                    &vertex_buffer_mappings,
                                    desc.layout,
                                    primitive_class,
                                )?;
                                combined_fs = Some(fs);
                                Some(vs)
                            }
                            _ => None,
                        };
                        let vs = match combined {
                            Some(vs) => vs,
                            None => self.load_shader(
                                vertex_stage,
                                &vertex_buffer_mappings,
                                desc.layout,
                                primitive_class,
                                naga::ShaderStage::Vertex,
                            )?,
                        };

                        descriptor.setVertexFunction(Some(&vs.function));

                        if supports_mutability {
                            Self::set_buffers_mutability(
                                &descriptor.vertexBuffers(),
                                vs.immutable_buffer_mask,
                            );
                        }

                        vs_info = Some(super::PipelineStageInfo {
                            immediates: desc.layout.immediates_infos.vs,
                            sizes_slot: desc.layout.per_stage_map.vs.sizes_buffer,
                            sized_bindings: vs.sized_bindings,
                            vertex_buffer_mappings: vertex_buffer_mappings.into(),
                            library: Some(vs.library),
                            raw_wg_size: MTLSize {
                                width: 0,
                                height: 0,
                                depth: 0,
                            },
                            work_group_memory_sizes: vec![],
                        });
                    }

                    // Set the pipeline vertex buffer info
                    if !vertex_buffers.is_empty() {
                        let vertex_descriptor = MTLVertexDescriptor::new();
                        for (i, vb) in vertex_buffers.iter().enumerate() {
                            let Some(vb) = vb else {
                                continue;
                            };

                            let buffer_index = MAX_BUFFERS as usize - 1 - i;
                            let buffer_desc = unsafe {
                                vertex_descriptor
                                    .layouts()
                                    .objectAtIndexedSubscript(buffer_index)
                            };

                            // Metal expects the stride to be the actual size of the attributes.
                            // The semantics of array_stride == 0 can be achieved by setting
                            // the step function to constant and rate to 0.
                            if vb.array_stride == 0 {
                                let stride = vb
                                    .attributes
                                    .iter()
                                    .map(|attribute| attribute.offset + attribute.format.size())
                                    .max()
                                    .unwrap_or(0);
                                unsafe {
                                    buffer_desc.setStride(wgt::math::align_to(
                                        NSUInteger::try_from(stride).unwrap(),
                                        4,
                                    ))
                                };
                                buffer_desc.setStepFunction(MTLVertexStepFunction::Constant);
                                unsafe { buffer_desc.setStepRate(0) };
                            } else {
                                unsafe { buffer_desc.setStride(vb.array_stride as _) };
                                buffer_desc.setStepFunction(conv::map_step_mode(vb.step_mode));
                            }

                            for at in vb.attributes {
                                let attribute_desc = unsafe {
                                    vertex_descriptor
                                        .attributes()
                                        .objectAtIndexedSubscript(at.shader_location as _)
                                };
                                attribute_desc.setFormat(conv::map_vertex_format(at.format));
                                unsafe { attribute_desc.setBufferIndex(buffer_index) };
                                unsafe { attribute_desc.setOffset(at.offset as _) };
                            }
                        }
                        descriptor.setVertexDescriptor(Some(&vertex_descriptor));
                    }

                    MetalGenericRenderPipelineDescriptor::Standard(descriptor)
                }
                crate::VertexProcessor::Mesh {
                    ref task_stage,
                    ref mesh_stage,
                } => {
                    // Mesh pipeline specific setup

                    vs_info = None;
                    let descriptor = MTLMeshRenderPipelineDescriptor::new();

                    // Setup task stage
                    if let Some(ref task_stage) = task_stage {
                        let ts = self.load_shader(
                            task_stage,
                            &[],
                            desc.layout,
                            primitive_class,
                            naga::ShaderStage::Task,
                        )?;
                        unsafe { descriptor.setObjectFunction(Some(&ts.function)) };
                        if supports_mutability {
                            Self::set_buffers_mutability(
                                &descriptor.meshBuffers(),
                                ts.immutable_buffer_mask,
                            );
                        }
                        ts_info = Some(super::PipelineStageInfo {
                            immediates: desc.layout.immediates_infos.ts,
                            sizes_slot: desc.layout.per_stage_map.ts.sizes_buffer,
                            sized_bindings: ts.sized_bindings,
                            vertex_buffer_mappings: Default::default(),
                            library: Some(ts.library),
                            raw_wg_size: ts.wg_size,
                            work_group_memory_sizes: ts.wg_memory_sizes,
                        });
                    } else {
                        ts_info = None;
                    }

                    // Setup mesh stage
                    {
                        let ms = self.load_shader(
                            mesh_stage,
                            &[],
                            desc.layout,
                            primitive_class,
                            naga::ShaderStage::Mesh,
                        )?;
                        unsafe { descriptor.setMeshFunction(Some(&ms.function)) };
                        if supports_mutability {
                            Self::set_buffers_mutability(
                                &descriptor.meshBuffers(),
                                ms.immutable_buffer_mask,
                            );
                        }
                        ms_info = Some(super::PipelineStageInfo {
                            immediates: desc.layout.immediates_infos.ms,
                            sizes_slot: desc.layout.per_stage_map.ms.sizes_buffer,
                            sized_bindings: ms.sized_bindings,
                            vertex_buffer_mappings: Default::default(),
                            library: Some(ms.library),
                            raw_wg_size: ms.wg_size,
                            work_group_memory_sizes: ms.wg_memory_sizes,
                        });
                    }

                    MetalGenericRenderPipelineDescriptor::Mesh(descriptor)
                }
            };

            let raw_triangle_fill_mode = match desc.primitive.polygon_mode {
                wgt::PolygonMode::Fill => MTLTriangleFillMode::Fill,
                wgt::PolygonMode::Line => MTLTriangleFillMode::Lines,
                wgt::PolygonMode::Point => panic!(
                    "{:?} is not enabled for this backend",
                    wgt::Features::POLYGON_MODE_POINT
                ),
            };

            // Fragment shader
            let fs_info = match desc.fragment_stage {
                Some(ref stage) => {
                    let is_combined = combined_fs.is_some();
                    let fs = match combined_fs {
                        Some(fs) => fs,
                        None => self.load_shader(
                            stage,
                            &[],
                            desc.layout,
                            primitive_class,
                            naga::ShaderStage::Fragment,
                        )?,
                    };

                    unsafe { descriptor.setFragmentFunction(Some(&fs.function)) };
                    if supports_mutability {
                        Self::set_buffers_mutability(
                            &descriptor.fragmentBuffers(),
                            fs.immutable_buffer_mask,
                        );
                    }

                    // Combined V+F MSL emits a single `struct _mslBufferSizes` shared by
                    // both entry points, so when the fragment stage reads `_buffer_sizes`
                    // its byte length must also cover any vertex buffer size fields.
                    let fs_vertex_buffer_mappings = if is_combined && !fs.sized_bindings.is_empty()
                    {
                        vs_info
                            .as_ref()
                            .map(|vs| Arc::clone(&vs.vertex_buffer_mappings))
                            .unwrap_or_default()
                    } else {
                        Default::default()
                    };

                    Some(super::PipelineStageInfo {
                        immediates: desc.layout.immediates_infos.fs,
                        sizes_slot: desc.layout.per_stage_map.fs.sizes_buffer,
                        sized_bindings: fs.sized_bindings,
                        vertex_buffer_mappings: fs_vertex_buffer_mappings,
                        library: Some(fs.library),
                        raw_wg_size: MTLSize {
                            width: 0,
                            height: 0,
                            depth: 0,
                        },
                        work_group_memory_sizes: vec![],
                    })
                }
                None => {
                    // TODO: This is a workaround for what appears to be a Metal validation bug
                    // A pixel format is required even though no attachments are provided
                    if desc.color_targets.is_empty() && desc.depth_stencil.is_none() {
                        descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
                    }
                    None
                }
            };

            // Setup pipeline color attachments
            for (i, ct) in desc.color_targets.iter().enumerate() {
                let at_descriptor =
                    unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(i) };
                let ct = if let Some(color_target) = ct.as_ref() {
                    color_target
                } else {
                    at_descriptor.setPixelFormat(MTLPixelFormat::Invalid);
                    continue;
                };

                let raw_format = self
                    .shared
                    .private_texture_format_caps
                    .map_format(ct.format);
                at_descriptor.setPixelFormat(raw_format);
                at_descriptor.setWriteMask(conv::map_color_write(ct.write_mask));

                if let Some(ref blend) = ct.blend {
                    at_descriptor.setBlendingEnabled(true);
                    let (color_op, color_src, color_dst) = conv::map_blend_component(&blend.color);
                    let (alpha_op, alpha_src, alpha_dst) = conv::map_blend_component(&blend.alpha);

                    at_descriptor.setRgbBlendOperation(color_op);
                    at_descriptor.setSourceRGBBlendFactor(color_src);
                    at_descriptor.setDestinationRGBBlendFactor(color_dst);

                    at_descriptor.setAlphaBlendOperation(alpha_op);
                    at_descriptor.setSourceAlphaBlendFactor(alpha_src);
                    at_descriptor.setDestinationAlphaBlendFactor(alpha_dst);
                }
            }

            // Setup depth stencil state
            let depth_stencil = match desc.depth_stencil {
                Some(ref ds) => {
                    let raw_format = self
                        .shared
                        .private_texture_format_caps
                        .map_format(ds.format);
                    let aspects = crate::FormatAspects::from(ds.format);
                    if aspects.contains(crate::FormatAspects::DEPTH) {
                        descriptor.setDepthAttachmentPixelFormat(raw_format);
                    }
                    if aspects.contains(crate::FormatAspects::STENCIL) {
                        descriptor.setStencilAttachmentPixelFormat(raw_format);
                    }

                    let ds_descriptor = create_depth_stencil_desc(ds);
                    let raw = self
                        .shared
                        .device
                        .newDepthStencilStateWithDescriptor(&ds_descriptor)
                        .unwrap();
                    Some((raw, ds.bias))
                }
                None => None,
            };

            // Setup multisample state
            if desc.multisample.count != 1 {
                //TODO: handle sample mask
                match descriptor {
                    MetalGenericRenderPipelineDescriptor::Standard(ref inner) => {
                        #[allow(deprecated)]
                        inner.setSampleCount(desc.multisample.count as _);
                    }
                    MetalGenericRenderPipelineDescriptor::Mesh(ref inner) => {
                        unsafe { inner.setRasterSampleCount(desc.multisample.count as _) };
                    }
                }
                descriptor.setAlphaToCoverageEnabled(desc.multisample.alpha_to_coverage_enabled);
                //descriptor.set_alpha_to_one_enabled(desc.multisample.alpha_to_one_enabled);
            }

            // Set debug label
            if let Some(name) = desc.label {
                descriptor.setLabel(Some(&NSString::from_str(name)));
            }
            if let Some(mv) = desc.multiview_mask {
                unsafe {
                    descriptor.setMaxVertexAmplificationCount(mv.get().count_ones() as usize)
                };
            }
            // Direct draws always use `raw`, and the ICB-capable variant below
            // only executes multi-draws lowered to ICBs. Using the variant for
            // everything would break debugging under Metal's shader validation
            // layer: on macOS 27 (M4 Max) with MTL_SHADER_VALIDATION=1, a
            // pipeline created with `supportIndirectCommandBuffers` reads zeros
            // from a program-scope `constant` array indexed at runtime, so a
            // vertex shader that takes its positions from one draws nothing.
            // Without that layer, and on the iOS and tvOS devices tested even
            // with it, both states render identically. Multiview pipelines get
            // no variant because ICB execution under vertex amplification is
            // untested.
            let request_icb_support = desc.multiview_mask.is_none()
                && self.icb.as_ref().is_some_and(|icb| match descriptor {
                    MetalGenericRenderPipelineDescriptor::Standard(_) => true,
                    MetalGenericRenderPipelineDescriptor::Mesh(_) => icb.lowers_mesh_draws(),
                });
            // Create the pipeline from descriptor
            let create = |descriptor: &MetalGenericRenderPipelineDescriptor| match descriptor {
                MetalGenericRenderPipelineDescriptor::Standard(d) => self
                    .shared
                    .device
                    .newRenderPipelineStateWithDescriptor_error(d),
                MetalGenericRenderPipelineDescriptor::Mesh(d) => self
                    .shared
                    .device
                    .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
                        d,
                        MTLPipelineOption::empty(),
                        None,
                    ),
            };
            let raw = create(&descriptor).map_err(|e| {
                crate::PipelineError::Linkage(
                    wgt::ShaderStages::VERTEX | wgt::ShaderStages::FRAGMENT,
                    format!("new_render_pipeline_state: {e:?}"),
                )
            })?;
            let icb_raw = if request_icb_support {
                descriptor.setSupportIndirectCommandBuffers(true);
                create(&descriptor)
                    .inspect_err(|error| {
                        log::debug!(
                            "Metal rejected the ICB-capable variant of render pipeline {:?}, \
                             so its multi-draws will use the per-draw loop. Fragment shaders \
                             that access textures cause this. Metal error: {error:?}",
                            desc.label,
                        );
                    })
                    .ok()
            } else {
                None
            };

            self.counters.render_pipelines.add(1);

            Ok(super::RenderPipeline {
                raw,
                icb_raw,
                vs_info,
                fs_info,
                ts_info,
                ms_info,
                raw_primitive_type,
                raw_triangle_fill_mode,
                raw_front_winding: conv::map_winding(desc.primitive.front_face),
                raw_cull_mode: conv::map_cull_mode(desc.primitive.cull_mode),
                raw_depth_clip_mode: if self.features.contains(wgt::Features::DEPTH_CLIP_CONTROL) {
                    Some(if desc.primitive.unclipped_depth {
                        MTLDepthClipMode::Clamp
                    } else {
                        MTLDepthClipMode::Clip
                    })
                } else {
                    None
                },
                depth_stencil,
            })
        })
    }

    unsafe fn destroy_render_pipeline(&self, _pipeline: super::RenderPipeline) {
        self.counters.render_pipelines.sub(1);
    }

    unsafe fn create_compute_pipeline(
        &self,
        desc: &crate::ComputePipelineDescriptor<
            super::PipelineLayout,
            super::ShaderModule,
            super::PipelineCache,
        >,
    ) -> Result<super::ComputePipeline, crate::PipelineError> {
        autoreleasepool(|_| {
            let descriptor = MTLComputePipelineDescriptor::new();

            let module = desc.stage.module;
            let cs = if let ShaderModuleSource::Passthrough(passthrough_desc) = &module.source {
                let size = passthrough_desc.num_workgroups[desc.stage.entry_point];
                CompiledShader {
                    library: passthrough_desc.library.clone(),
                    function: passthrough_desc
                        .library
                        .newFunctionWithName(&NSString::from_str(desc.stage.entry_point))
                        .ok_or(crate::PipelineError::EntryPoint(naga::ShaderStage::Compute))?,
                    wg_size: MTLSize {
                        width: size.0 as usize,
                        height: size.1 as usize,
                        depth: size.2 as usize,
                    },
                    wg_memory_sizes: vec![],
                    sized_bindings: vec![],
                    immutable_buffer_mask: 0,
                }
            } else {
                self.load_shader(
                    &desc.stage,
                    &[],
                    desc.layout,
                    MTLPrimitiveTopologyClass::Unspecified,
                    naga::ShaderStage::Compute,
                )?
            };

            descriptor.setComputeFunction(Some(&cs.function));

            // https://developer.apple.com/documentation/metal/mtlpipelinebufferdescriptor/mutability
            if available!(macos = 10.13, ios = 11.0, tvos = 11.0, visionos = 1.0) {
                Self::set_buffers_mutability(&descriptor.buffers(), cs.immutable_buffer_mask);
            }

            let cs_info = super::PipelineStageInfo {
                library: Some(cs.library),
                immediates: desc.layout.immediates_infos.cs,
                sizes_slot: desc.layout.per_stage_map.cs.sizes_buffer,
                sized_bindings: cs.sized_bindings,
                vertex_buffer_mappings: Default::default(),
                raw_wg_size: cs.wg_size,
                work_group_memory_sizes: cs.wg_memory_sizes,
            };

            if let Some(name) = desc.label {
                descriptor.setLabel(Some(&NSString::from_str(name)));
            }

            let raw = self
                .shared
                .device
                .newComputePipelineStateWithDescriptor_options_reflection_error(
                    &descriptor,
                    MTLPipelineOption::empty(),
                    None,
                );

            let raw: Retained<ProtocolObject<dyn MTLComputePipelineState>> =
                raw.map_err(|e: Retained<NSError>| {
                    crate::PipelineError::Linkage(
                        wgt::ShaderStages::COMPUTE,
                        format!("new_compute_pipeline_state: {e:?}"),
                    )
                })?;

            self.counters.compute_pipelines.add(1);

            Ok(super::ComputePipeline { raw, cs_info })
        })
    }

    unsafe fn destroy_compute_pipeline(&self, _pipeline: super::ComputePipeline) {
        self.counters.compute_pipelines.sub(1);
    }

    unsafe fn create_ray_tracing_pipeline(
        &self,
        _desc: &crate::RayTracingPipelineDescriptor<
            super::PipelineLayout,
            super::ShaderModule,
            super::PipelineCache,
        >,
    ) -> Result<super::RayTracingPipeline, crate::PipelineError> {
        unimplemented!("Ray tracing pipelines are unsupported on Metal")
    }

    unsafe fn destroy_ray_tracing_pipeline(&self, _pipeline: super::RayTracingPipeline) {
        unimplemented!("Ray tracing pipelines are unsupported on Metal")
    }

    unsafe fn get_raytracing_pipeline_group_data(
        &self,
        _pipeline: &super::RayTracingPipeline,
        _groups: core::ops::Range<u32>,
    ) -> Result<Vec<u8>, crate::DeviceError> {
        unimplemented!("Ray tracing pipelines are unsupported on Metal")
    }

    unsafe fn create_pipeline_cache(
        &self,
        _desc: &crate::PipelineCacheDescriptor<'_>,
    ) -> Result<super::PipelineCache, crate::PipelineCacheError> {
        Ok(super::PipelineCache)
    }
    unsafe fn destroy_pipeline_cache(&self, _: super::PipelineCache) {}

    unsafe fn create_query_set(
        &self,
        desc: &wgt::QuerySetDescriptor<crate::Label>,
    ) -> DeviceResult<super::QuerySet> {
        autoreleasepool(|_| {
            match desc.ty {
                wgt::QueryType::Occlusion => {
                    let size = desc.count as u64 * crate::QUERY_SIZE;
                    let options = MTLResourceOptions::empty();
                    //TODO: HazardTrackingModeUntracked
                    let raw_buffer = self
                        .shared
                        .device
                        .newBufferWithLength_options(size as usize, options)
                        .unwrap();
                    if let Some(label) = desc.label {
                        raw_buffer.setLabel(Some(&NSString::from_str(label)));
                    }
                    Ok(super::QuerySet {
                        raw_buffer,
                        counter_sample_buffer: None,
                        ty: desc.ty,
                    })
                }
                wgt::QueryType::Timestamp => {
                    let size = desc.count as u64 * crate::QUERY_SIZE;
                    let device = &self.shared.device;
                    let destination_buffer = device
                        .newBufferWithLength_options(size as usize, MTLResourceOptions::empty())
                        .unwrap();

                    let csb_desc = MTLCounterSampleBufferDescriptor::new();
                    csb_desc.setStorageMode(MTLStorageMode::Shared);
                    unsafe { csb_desc.setSampleCount(desc.count as _) };
                    if let Some(label) = desc.label {
                        csb_desc.setLabel(&NSString::from_str(label));
                    }

                    let counter_sets = device.counterSets().unwrap();
                    let timestamp_counter = match counter_sets
                        .iter()
                        .find(|cs| &*cs.name() == ns_string!("timestamp"))
                    {
                        Some(counter) => counter,
                        None => {
                            log::error!("Failed to obtain timestamp counter set.");
                            return Err(crate::DeviceError::Unexpected);
                        }
                    };
                    csb_desc.setCounterSet(Some(&timestamp_counter));

                    let counter_sample_buffer =
                        match device.newCounterSampleBufferWithDescriptor_error(&csb_desc) {
                            Ok(buffer) => buffer,
                            Err(err) => {
                                log::error!("Failed to create counter sample buffer: {err:?}");
                                return Err(crate::DeviceError::Unexpected);
                            }
                        };

                    self.counters.query_sets.add(1);

                    Ok(super::QuerySet {
                        raw_buffer: destination_buffer,
                        counter_sample_buffer: Some(counter_sample_buffer),
                        ty: desc.ty,
                    })
                }
                _ => {
                    todo!()
                }
            }
        })
    }

    unsafe fn destroy_query_set(&self, _set: super::QuerySet) {
        self.counters.query_sets.sub(1);
    }

    unsafe fn create_fence(&self) -> DeviceResult<super::Fence> {
        self.counters.fences.add(1);
        // https://developer.apple.com/documentation/metal/mtlsharedevent
        let shared_event = if available!(macos = 10.14, ios = 12.0, tvos = 12.0, visionos = 1.0) {
            self.shared.device.newSharedEvent() // This should be supported on said devices, but some sandbox environments may still restrict it, making it return `None`.
        } else {
            None
        };
        Ok(super::Fence {
            sync: Arc::new((CondvarMutex::new(0), Condvar::new())),
            shared_event,
        })
    }

    unsafe fn destroy_fence(&self, _fence: super::Fence) {
        self.counters.fences.sub(1);
    }

    unsafe fn get_fence_value(&self, fence: &super::Fence) -> DeviceResult<crate::FenceValue> {
        Ok(fence.get_latest())
    }
    unsafe fn wait(
        &self,
        fence: &super::Fence,
        wait_value: crate::FenceValue,
        timeout: Option<core::time::Duration>,
    ) -> DeviceResult<bool> {
        let (ref mutex, ref condvar) = *fence.sync;
        let mut lock = mutex.lock();

        if wait_value <= *lock {
            return Ok(true);
        }

        if let Some(timeout) = timeout {
            let result = condvar.wait_while_for(&mut lock, |value| *value < wait_value, timeout);
            if result.timed_out() {
                return Ok(*lock >= wait_value);
            }
        } else {
            condvar.wait_while(&mut lock, |value| *value < wait_value);
        }

        Ok(true)
    }

    unsafe fn start_graphics_debugger_capture(&self) -> bool {
        // https://developer.apple.com/documentation/metal/mtlcapturemanager
        if !available!(macos = 10.13, ios = 11.0, tvos = 11.0, visionos = 1.0) {
            return false;
        }
        let device = &self.shared.device;
        let shared_capture_manager = unsafe { MTLCaptureManager::sharedCaptureManager() };
        let default_capture_scope = shared_capture_manager.newCaptureScopeWithDevice(device);
        shared_capture_manager.setDefaultCaptureScope(Some(&default_capture_scope));
        #[allow(deprecated)]
        shared_capture_manager.startCaptureWithScope(&default_capture_scope);
        default_capture_scope.beginScope();
        true
    }

    unsafe fn stop_graphics_debugger_capture(&self) {
        let shared_capture_manager = unsafe { MTLCaptureManager::sharedCaptureManager() };
        if let Some(default_capture_scope) = shared_capture_manager.defaultCaptureScope() {
            default_capture_scope.endScope();
        }
        shared_capture_manager.stopCapture();
    }

    unsafe fn get_acceleration_structure_build_sizes(
        &self,
        descriptor: &crate::GetAccelerationStructureBuildSizesDescriptor<super::Buffer>,
    ) -> crate::AccelerationStructureBuildSizes {
        let acceleration_structure_descriptor =
            conv::map_acceleration_structure_descriptor(descriptor.entries, descriptor.flags);
        let info = self
            .shared
            .device
            .accelerationStructureSizesWithDescriptor(&acceleration_structure_descriptor);
        crate::AccelerationStructureBuildSizes {
            acceleration_structure_size: info.accelerationStructureSize as u64,
            update_scratch_size: info.refitScratchBufferSize as u64,
            build_scratch_size: info.buildScratchBufferSize as u64,
        }
    }

    unsafe fn get_acceleration_structure_device_address(
        &self,
        acceleration_structure: &super::AccelerationStructure,
    ) -> wgt::BufferAddress {
        acceleration_structure.raw.gpuResourceID().to_raw()
    }

    unsafe fn create_acceleration_structure(
        &self,
        descriptor: &crate::AccelerationStructureDescriptor,
    ) -> Result<super::AccelerationStructure, crate::DeviceError> {
        // self.counters.acceleration_structures.add(1);
        autoreleasepool(|_| {
            Ok(super::AccelerationStructure {
                raw: self
                    .shared
                    .device
                    .newAccelerationStructureWithSize(descriptor.size as usize)
                    .ok_or(crate::DeviceError::OutOfMemory)?,
            })
        })
    }

    unsafe fn destroy_acceleration_structure(
        &self,
        _acceleration_structure: super::AccelerationStructure,
    ) {
        // self.counters.acceleration_structures.sub(1);
    }

    fn tlas_instance_to_bytes(&self, instance: TlasInstance, to_extend: &mut Vec<u8>) {
        let temp = MTLIndirectAccelerationStructureInstanceDescriptor {
            transformationMatrix: MTLPackedFloat4x3 {
                columns: [
                    MTLPackedFloat3 {
                        x: instance.transform[0],
                        y: instance.transform[4],
                        z: instance.transform[8],
                    },
                    MTLPackedFloat3 {
                        x: instance.transform[1],
                        y: instance.transform[5],
                        z: instance.transform[9],
                    },
                    MTLPackedFloat3 {
                        x: instance.transform[2],
                        y: instance.transform[6],
                        z: instance.transform[10],
                    },
                    MTLPackedFloat3 {
                        x: instance.transform[3],
                        y: instance.transform[7],
                        z: instance.transform[11],
                    },
                ],
            },
            options: conv::map_acceleration_structure_instance_flags(instance.flags),
            mask: instance.mask as u32,
            intersectionFunctionTableOffset: instance.pipeline_intersection_data_offset,
            userID: instance.custom_data,
            accelerationStructureID: unsafe { MTLResourceID::from_raw(instance.blas_address) },
        };

        wgt::bytemuck_wrapper!(unsafe struct Desc(MTLIndirectAccelerationStructureInstanceDescriptor));

        to_extend.extend_from_slice(bytemuck::bytes_of(&Desc::wrap(temp)))
    }

    fn get_internal_counters(&self) -> wgt::HalCounters {
        self.counters.as_ref().clone()
    }

    fn check_if_oom(&self) -> Result<(), crate::DeviceError> {
        // TODO: see https://github.com/gfx-rs/wgpu/issues/7460

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Adapter as _, Device as _, Instance as _};

    #[test]
    fn mtl_library_cache_hits_evicts_and_combines_vf() {
        let instance = unsafe {
            super::super::Instance::init(&crate::InstanceDescriptor {
                name: "test",
                flags: wgt::InstanceFlags::empty(),
                memory_budget_thresholds: wgt::MemoryBudgetThresholds::default(),
                backend_options: wgt::BackendOptions::default(),
                telemetry: None,
                display: None,
            })
            .unwrap()
        };
        let adapters = unsafe { instance.enumerate_adapters(None, None) };
        if adapters.is_empty() {
            return;
        }
        let open = unsafe {
            adapters[0].adapter.open(
                adapters[0].features,
                &adapters[0].capabilities.limits,
                &wgt::MemoryHints::Performance,
                0,
            )
        }
        .unwrap();
        let dev = &open.device;

        // 1. Direct cache hit vs miss across options & LRU eviction.
        let src_a = "kernel void k_a(device uint* x [[buffer(0)]]) { *x = 1u; }";
        let lib_a1 = dev.get_or_compile_msl_library(false, false, src_a).unwrap();
        let lib_a2 = dev.get_or_compile_msl_library(false, false, src_a).unwrap();
        assert_eq!(Retained::as_ptr(&lib_a1), Retained::as_ptr(&lib_a2));

        let lib_a_inv = dev.get_or_compile_msl_library(true, false, src_a).unwrap();
        assert_ne!(Retained::as_ptr(&lib_a1), Retained::as_ptr(&lib_a_inv));
        assert_eq!(dev.library_cache.lock().entries.len(), 2);

        // 2. Combined V+F shares one MTLLibrary across vs_info and fs_info, and a second pipeline hits cache.
        let wgsl = "
            @vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
                return vec4<f32>(f32(vi), 0.0, 0.0, 1.0);
            }
            @fragment fn fs_main() -> @location(0) vec4<f32> {
                return vec4<f32>(1.0, 0.0, 0.0, 1.0);
            }
        ";
        let module = naga::front::wgsl::parse_str(wgsl).unwrap();
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        let shader_mod = unsafe {
            dev.create_shader_module(
                &crate::ShaderModuleDescriptor {
                    label: None,
                    runtime_checks: wgt::ShaderRuntimeChecks::default(),
                },
                crate::ShaderInput::Naga(crate::NagaShader {
                    module: Cow::Owned(module),
                    info,
                    debug_source: None,
                }),
            )
        }
        .unwrap();
        let layout = unsafe {
            dev.create_pipeline_layout(&crate::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[],
                immediate_size: 0,
                flags: crate::PipelineLayoutFlags::empty(),
            })
        }
        .unwrap();

        let make_pipe = |blend| unsafe {
            dev.create_render_pipeline(&crate::RenderPipelineDescriptor {
                label: None,
                layout: &layout,
                vertex_processor: crate::VertexProcessor::Standard {
                    vertex_buffers: &[],
                    vertex_stage: crate::ProgrammableStage {
                        module: &shader_mod,
                        entry_point: "vs_main",
                        constants: &Default::default(),
                        zero_initialize_workgroup_memory: true,
                    },
                },
                primitive: wgt::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgt::MultisampleState::default(),
                fragment_stage: Some(crate::ProgrammableStage {
                    module: &shader_mod,
                    entry_point: "fs_main",
                    constants: &Default::default(),
                    zero_initialize_workgroup_memory: true,
                }),
                color_targets: &[Some(wgt::ColorTargetState {
                    format: wgt::TextureFormat::Rgba8Unorm,
                    blend,
                    write_mask: wgt::ColorWrites::ALL,
                })],
                multiview_mask: None,
                cache: None,
            })
        };

        let p1 = make_pipe(None).unwrap();
        let vs_lib1 = p1.vs_info.as_ref().unwrap().library.as_ref().unwrap();
        let fs_lib1 = p1.fs_info.as_ref().unwrap().library.as_ref().unwrap();
        assert_eq!(Retained::as_ptr(vs_lib1), Retained::as_ptr(fs_lib1));
        assert_eq!(dev.library_cache.lock().entries.len(), 3);

        let p2 = make_pipe(Some(wgt::BlendState::ALPHA_BLENDING)).unwrap();
        let vs_lib2 = p2.vs_info.as_ref().unwrap().library.as_ref().unwrap();
        assert_eq!(Retained::as_ptr(vs_lib1), Retained::as_ptr(vs_lib2));
        assert_eq!(dev.library_cache.lock().entries.len(), 3);

        unsafe {
            dev.destroy_render_pipeline(p1);
            dev.destroy_render_pipeline(p2);
            dev.destroy_pipeline_layout(layout);
            dev.destroy_shader_module(shader_mod);
        }

        // 3. Bounded LRU eviction caps at MAX_CACHED_LIBRARIES.
        let mut cache = MtlLibraryCache::default();
        for i in 0..(MAX_CACHED_LIBRARIES + 10) {
            let s = format!("src_{i}");
            let k = MtlLibraryCache::key(&s, MTLLanguageVersion::Version3_0, false, false);
            cache.insert_or_get(k, &s, lib_a1.clone());
        }
        assert_eq!(cache.entries.len(), MAX_CACHED_LIBRARIES);
        let evicted = MtlLibraryCache::key("src_0", MTLLanguageVersion::Version3_0, false, false);
        assert!(cache.get(evicted, "src_0").is_none());
    }
}
