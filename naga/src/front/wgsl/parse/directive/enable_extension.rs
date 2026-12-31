//! `enable …;` extensions in WGSL.
//!
//! The focal point of this module is the [`EnableExtension`] API.

use crate::front::wgsl::{Error, Result};
use crate::Span;

use alloc::boxed::Box;

/// Tracks the status of every enable-extension known to Naga.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct EnableExtensions {
    wgpu_mesh_shader: bool,
    wgpu_ray_query: bool,
    wgpu_ray_query_vertex_return: bool,
    wgpu_ray_tracing_pipeline: bool,
    wgpu_ray_tracing_invocation_reorder: bool,
    dual_source_blending: bool,
    /// Whether `enable f16;` was written earlier in the shader module.
    f16: bool,
    /// Whether `enable wgpu_f64;` was written earlier in the shader module.
    wgpu_f64: bool,
    /// Whether `enable wgpu_int16;` was written earlier in the shader module.
    wgpu_int16: bool,
    /// Whether `enable wgpu_int64;` was written earlier in the shader module.
    wgpu_int64: bool,
    clip_distances: bool,
    wgpu_cooperative_matrix: bool,
    draw_index: bool,
    primitive_index: bool,
    per_vertex: bool,
    wgpu_binding_array: bool,
    debug_printf: bool,
    view_instancing: bool,
}

impl EnableExtensions {
    pub(crate) const fn empty() -> Self {
        Self {
            wgpu_mesh_shader: false,
            wgpu_ray_query: false,
            wgpu_ray_query_vertex_return: false,
            wgpu_ray_tracing_pipeline: false,
            wgpu_ray_tracing_invocation_reorder: false,
            f16: false,
            wgpu_int16: false,
            wgpu_int64: false,
            dual_source_blending: false,
            clip_distances: false,
            wgpu_cooperative_matrix: false,
            draw_index: false,
            primitive_index: false,
            per_vertex: false,
            wgpu_binding_array: false,
            debug_printf: false,
            wgpu_f64: false,
            view_instancing: false,
        }
    }

    /// Add an enable-extension to the set requested by a module.
    pub(crate) const fn add(&mut self, ext: ImplementedEnableExtension) {
        let field = match ext {
            ImplementedEnableExtension::WgpuMeshShader => &mut self.wgpu_mesh_shader,
            ImplementedEnableExtension::WgpuRayQuery => &mut self.wgpu_ray_query,
            ImplementedEnableExtension::WgpuRayQueryVertexReturn => {
                &mut self.wgpu_ray_query_vertex_return
            }
            ImplementedEnableExtension::WgpuRayTracingPipeline => {
                &mut self.wgpu_ray_tracing_pipeline
            }
            ImplementedEnableExtension::WgpuRayTracingInvocationReorder => {
                &mut self.wgpu_ray_tracing_invocation_reorder
            }
            ImplementedEnableExtension::DualSourceBlending => &mut self.dual_source_blending,
            ImplementedEnableExtension::F16 => &mut self.f16,
            ImplementedEnableExtension::WgpuInt16 => &mut self.wgpu_int16,
            ImplementedEnableExtension::WgpuInt64 => &mut self.wgpu_int64,
            ImplementedEnableExtension::ClipDistances => &mut self.clip_distances,
            ImplementedEnableExtension::WgpuCooperativeMatrix => &mut self.wgpu_cooperative_matrix,
            ImplementedEnableExtension::DrawIndex => &mut self.draw_index,
            ImplementedEnableExtension::PrimitiveIndex => &mut self.primitive_index,
            ImplementedEnableExtension::WgpuPerVertex => &mut self.per_vertex,
            ImplementedEnableExtension::WgpuBindingArray => &mut self.wgpu_binding_array,
            ImplementedEnableExtension::WgpuDebugPrintf => &mut self.debug_printf,
            ImplementedEnableExtension::WgpuF64 => &mut self.wgpu_f64,
            ImplementedEnableExtension::ViewInstancing => &mut self.view_instancing,
        };
        *field = true;
    }

    /// Query whether an enable-extension tracked here has been requested.
    pub(crate) const fn contains(&self, ext: ImplementedEnableExtension) -> bool {
        match ext {
            ImplementedEnableExtension::WgpuMeshShader => self.wgpu_mesh_shader,
            ImplementedEnableExtension::WgpuRayQuery => self.wgpu_ray_query,
            ImplementedEnableExtension::WgpuRayQueryVertexReturn => {
                self.wgpu_ray_query_vertex_return
            }
            ImplementedEnableExtension::WgpuRayTracingPipeline => self.wgpu_ray_tracing_pipeline,
            ImplementedEnableExtension::WgpuRayTracingInvocationReorder => {
                self.wgpu_ray_tracing_invocation_reorder
            }
            ImplementedEnableExtension::DualSourceBlending => self.dual_source_blending,
            ImplementedEnableExtension::F16 => self.f16,
            ImplementedEnableExtension::WgpuF64 => self.wgpu_f64,
            ImplementedEnableExtension::WgpuInt16 => self.wgpu_int16,
            ImplementedEnableExtension::WgpuInt64 => self.wgpu_int64,
            ImplementedEnableExtension::ClipDistances => self.clip_distances,
            ImplementedEnableExtension::WgpuCooperativeMatrix => self.wgpu_cooperative_matrix,
            ImplementedEnableExtension::DrawIndex => self.draw_index,
            ImplementedEnableExtension::PrimitiveIndex => self.primitive_index,
            ImplementedEnableExtension::WgpuPerVertex => self.per_vertex,
            ImplementedEnableExtension::WgpuBindingArray => self.wgpu_binding_array,
            ImplementedEnableExtension::WgpuDebugPrintf => self.debug_printf,
            ImplementedEnableExtension::ViewInstancing => self.view_instancing,
        }
    }

    pub(crate) fn require(
        &self,
        ext: ImplementedEnableExtension,
        span: Span,
    ) -> Result<'static, ()> {
        if !self.contains(ext) {
            Err(Box::new(Error::EnableExtensionNotEnabled {
                span,
                kind: ext.into(),
            }))
        } else {
            Ok(())
        }
    }
}

impl Default for EnableExtensions {
    fn default() -> Self {
        Self::empty()
    }
}

/// An enable-extension not guaranteed to be present in all environments.
///
/// WGSL spec.: <https://www.w3.org/TR/WGSL/#enable-extensions-sec>
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub enum EnableExtension {
    Implemented(ImplementedEnableExtension),
    Unimplemented(UnimplementedEnableExtension),
}

impl From<ImplementedEnableExtension> for EnableExtension {
    fn from(value: ImplementedEnableExtension) -> Self {
        Self::Implemented(value)
    }
}

impl EnableExtension {
    const F16: &'static str = "f16";
    const CLIP_DISTANCES: &'static str = "clip_distances";
    const DUAL_SOURCE_BLENDING: &'static str = "dual_source_blending";
    const MESH_SHADER: &'static str = "wgpu_mesh_shader";
    const RAY_QUERY: &'static str = "wgpu_ray_query";
    const RAY_QUERY_VERTEX_RETURN: &'static str = "wgpu_ray_query_vertex_return";
    const RAY_TRACING_PIPELINE: &'static str = "wgpu_ray_tracing_pipeline";
    const RAY_TRACING_INVOCATION_REORDER: &'static str = "wgpu_ray_tracing_invocation_reorder";
    const COOPERATIVE_MATRIX: &'static str = "wgpu_cooperative_matrix";
    const SUBGROUPS: &'static str = "subgroups";
    const PRIMITIVE_INDEX: &'static str = "primitive_index";
    const DRAW_INDEX: &'static str = "draw_index";
    const PER_VERTEX: &'static str = "wgpu_per_vertex";
    const BINDING_ARRAY: &'static str = "wgpu_binding_array";
    const F64: &'static str = "wgpu_f64";
    const INT16: &'static str = "wgpu_int16";
    const INT64: &'static str = "wgpu_int64";
    const DEBUG_PRINTF: &'static str = "wgpu_debug_printf";
    const VIEW_INSTANCING: &'static str = "view_instancing";

    /// Convert from a sentinel word in WGSL into its associated [`EnableExtension`], if possible.
    pub(crate) fn from_ident(word: &str, span: Span) -> Result<'_, Self> {
        Ok(match word {
            Self::F16 => Self::Implemented(ImplementedEnableExtension::F16),
            Self::CLIP_DISTANCES => Self::Implemented(ImplementedEnableExtension::ClipDistances),
            Self::DUAL_SOURCE_BLENDING => {
                Self::Implemented(ImplementedEnableExtension::DualSourceBlending)
            }
            Self::MESH_SHADER => Self::Implemented(ImplementedEnableExtension::WgpuMeshShader),
            Self::RAY_QUERY => Self::Implemented(ImplementedEnableExtension::WgpuRayQuery),
            Self::RAY_QUERY_VERTEX_RETURN => {
                Self::Implemented(ImplementedEnableExtension::WgpuRayQueryVertexReturn)
            }
            Self::RAY_TRACING_PIPELINE => {
                Self::Implemented(ImplementedEnableExtension::WgpuRayTracingPipeline)
            }
            Self::RAY_TRACING_INVOCATION_REORDER => {
                Self::Implemented(ImplementedEnableExtension::WgpuRayTracingInvocationReorder)
            }
            Self::COOPERATIVE_MATRIX => {
                Self::Implemented(ImplementedEnableExtension::WgpuCooperativeMatrix)
            }
            Self::SUBGROUPS => Self::Unimplemented(UnimplementedEnableExtension::Subgroups),
            Self::DRAW_INDEX => Self::Implemented(ImplementedEnableExtension::DrawIndex),
            Self::PRIMITIVE_INDEX => Self::Implemented(ImplementedEnableExtension::PrimitiveIndex),
            Self::PER_VERTEX => Self::Implemented(ImplementedEnableExtension::WgpuPerVertex),
            Self::BINDING_ARRAY => Self::Implemented(ImplementedEnableExtension::WgpuBindingArray),
            Self::F64 => Self::Implemented(ImplementedEnableExtension::WgpuF64),
            Self::INT16 => Self::Implemented(ImplementedEnableExtension::WgpuInt16),
            Self::INT64 => Self::Implemented(ImplementedEnableExtension::WgpuInt64),
            Self::DEBUG_PRINTF => Self::Implemented(ImplementedEnableExtension::WgpuDebugPrintf),
            Self::VIEW_INSTANCING => Self::Implemented(ImplementedEnableExtension::ViewInstancing),
            _ => return Err(Box::new(Error::UnknownEnableExtension(span, word))),
        })
    }

    /// Maps this [`EnableExtension`] into the sentinel word associated with it in WGSL.
    pub const fn to_ident(self) -> &'static str {
        match self {
            Self::Implemented(kind) => match kind {
                ImplementedEnableExtension::WgpuMeshShader => Self::MESH_SHADER,
                ImplementedEnableExtension::WgpuRayQuery => Self::RAY_QUERY,
                ImplementedEnableExtension::WgpuRayQueryVertexReturn => {
                    Self::RAY_QUERY_VERTEX_RETURN
                }
                ImplementedEnableExtension::WgpuCooperativeMatrix => Self::COOPERATIVE_MATRIX,
                ImplementedEnableExtension::DualSourceBlending => Self::DUAL_SOURCE_BLENDING,
                ImplementedEnableExtension::F16 => Self::F16,
                ImplementedEnableExtension::ClipDistances => Self::CLIP_DISTANCES,
                ImplementedEnableExtension::DrawIndex => Self::DRAW_INDEX,
                ImplementedEnableExtension::PrimitiveIndex => Self::PRIMITIVE_INDEX,
                ImplementedEnableExtension::WgpuRayTracingPipeline => Self::RAY_TRACING_PIPELINE,
                ImplementedEnableExtension::WgpuRayTracingInvocationReorder => {
                    Self::RAY_TRACING_INVOCATION_REORDER
                }
                ImplementedEnableExtension::WgpuPerVertex => Self::PER_VERTEX,
                ImplementedEnableExtension::WgpuBindingArray => Self::BINDING_ARRAY,
                ImplementedEnableExtension::WgpuF64 => Self::F64,
                ImplementedEnableExtension::WgpuInt16 => Self::INT16,
                ImplementedEnableExtension::WgpuInt64 => Self::INT64,
                ImplementedEnableExtension::WgpuDebugPrintf => Self::DEBUG_PRINTF,
                ImplementedEnableExtension::ViewInstancing => Self::VIEW_INSTANCING,
            },
            Self::Unimplemented(kind) => match kind {
                UnimplementedEnableExtension::Subgroups => Self::SUBGROUPS,
            },
        }
    }
}

/// A variant of [`EnableExtension::Implemented`].
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
#[cfg_attr(test, derive(strum::VariantArray))]
pub enum ImplementedEnableExtension {
    /// Enables `f16`/`half` primitive support in all shader languages.
    ///
    /// In the WGSL standard, this corresponds to [`enable f16;`].
    ///
    /// [`enable f16;`]: https://www.w3.org/TR/WGSL/#extension-f16
    F16,
    /// Enables the `blend_src` attribute in WGSL.
    ///
    /// In the WGSL standard, this corresponds to [`enable dual_source_blending;`].
    ///
    /// [`enable dual_source_blending;`]: https://www.w3.org/TR/WGSL/#extension-dual_source_blending
    DualSourceBlending,
    /// Enables the `clip_distances` variable in WGSL.
    ///
    /// In the WGSL standard, this corresponds to [`enable clip_distances;`].
    ///
    /// [`enable clip_distances;`]: https://www.w3.org/TR/WGSL/#extension-clip_distances
    ClipDistances,
    /// Enables the `wgpu_mesh_shader` extension, native only
    WgpuMeshShader,
    /// Enables the `wgpu_ray_query` extension, native only.
    WgpuRayQuery,
    /// Enables the `wgpu_ray_query_vertex_return` extension, native only.
    WgpuRayQueryVertexReturn,
    /// Enables the `wgpu_ray_tracing_pipeline` extension, native only.
    WgpuRayTracingPipeline,
    /// Enables the `wgpu_ray_tracing_invocation_reorder` extension, native only.
    ///
    /// This provides the `hit_object` type, the `hitObject*` built-in functions,
    /// and `reorderThread`.
    WgpuRayTracingInvocationReorder,
    /// Enables the `wgpu_cooperative_matrix` extension, native only.
    WgpuCooperativeMatrix,
    /// Enables the `draw_index` builtin. Not currently part of the WGSL spec but probably will be at some point.
    DrawIndex,
    /// Enables the `@builtin(primitive_index)` attribute in WGSL.
    ///
    /// In the WGSL standard, this corresponds to [`enable primitive-index;`].
    ///
    /// [`enable primitive-index;`]: https://www.w3.org/TR/WGSL/#extension-primitive_index
    PrimitiveIndex,
    /// Enables the `wgpu_per_vertex` extension, allows using `@interpolate(per_vertex)` attribute in WGSL, native only.
    WgpuPerVertex,
    /// Enables the `wgpu_binding_array` extension, native only.
    WgpuBindingArray,
    /// Enables `f64` 64-bit float support in WGSL, native only.
    WgpuF64,
    /// Enables `i16`/`u16` 16-bit integer support in WGSL, native only.
    WgpuInt16,
    /// Enables `i64`/`u64` 64-bit integer support in WGSL, native only.
    WgpuInt64,
    /// Enables the `wgpu_debug_printf` extension, allows using `debugPrintf`, native only.
    WgpuDebugPrintf,
    /// Enables the draft WebGPU `view_instancing` extension (`@builtin(view_index)`).
    ViewInstancing,
}

impl ImplementedEnableExtension {
    /// A slice of all variants of [`ImplementedEnableExtension`].
    pub const VARIANTS: &'static [Self] = &[
        Self::F16,
        Self::DualSourceBlending,
        Self::ClipDistances,
        Self::WgpuMeshShader,
        Self::WgpuRayQuery,
        Self::WgpuRayQueryVertexReturn,
        Self::WgpuRayTracingPipeline,
        Self::WgpuRayTracingInvocationReorder,
        Self::WgpuCooperativeMatrix,
        Self::DrawIndex,
        Self::PrimitiveIndex,
        Self::WgpuPerVertex,
        Self::WgpuBindingArray,
        Self::WgpuF64,
        Self::WgpuInt16,
        Self::WgpuInt64,
        Self::WgpuDebugPrintf,
        Self::ViewInstancing,
    ];

    /// Returns slice of all variants of [`ImplementedEnableExtension`].
    pub const fn all() -> &'static [Self] {
        Self::VARIANTS
    }

    /// Returns the capability required for this enable extension.
    pub const fn capability(self) -> crate::valid::Capabilities {
        use crate::valid::Capabilities as C;
        match self {
            Self::F16 => C::SHADER_FLOAT16,
            Self::DualSourceBlending => C::DUAL_SOURCE_BLENDING,
            Self::ClipDistances => C::CLIP_DISTANCES,
            Self::WgpuMeshShader => C::MESH_SHADER,
            Self::WgpuRayQuery => C::RAY_QUERY,
            Self::WgpuRayQueryVertexReturn => C::RAY_HIT_VERTEX_POSITION,
            Self::WgpuCooperativeMatrix => C::COOPERATIVE_MATRIX,
            Self::WgpuRayTracingPipeline => C::RAY_TRACING_PIPELINE,
            Self::WgpuRayTracingInvocationReorder => C::RAY_TRACING_INVOCATION_REORDER,
            Self::DrawIndex => C::DRAW_INDEX,
            Self::PrimitiveIndex => C::PRIMITIVE_INDEX,
            Self::WgpuPerVertex => C::PER_VERTEX,
            Self::WgpuBindingArray => C::BUFFER_BINDING_ARRAY
                .union(C::BUFFER_BINDING_ARRAY_NON_UNIFORM_INDEXING)
                .union(C::STORAGE_BUFFER_BINDING_ARRAY)
                .union(C::STORAGE_BUFFER_BINDING_ARRAY_NON_UNIFORM_INDEXING)
                .union(C::STORAGE_TEXTURE_BINDING_ARRAY)
                .union(C::STORAGE_TEXTURE_BINDING_ARRAY_NON_UNIFORM_INDEXING)
                .union(C::TEXTURE_AND_SAMPLER_BINDING_ARRAY)
                .union(C::TEXTURE_AND_SAMPLER_BINDING_ARRAY_NON_UNIFORM_INDEXING)
                .union(C::ACCELERATION_STRUCTURE_BINDING_ARRAY),
            Self::WgpuF64 => C::FLOAT64,
            Self::WgpuInt16 => C::SHADER_INT16,
            Self::WgpuInt64 => C::SHADER_INT64,
            Self::WgpuDebugPrintf => C::DEBUG_PRINTF,
            Self::ViewInstancing => C::MULTIVIEW,
        }
    }
}

#[test]
/// Asserts that the manual implementation of VARIANTS is the same as the derived strum version would be
/// while still allowing strum to be a dev-only dependency
fn test_manual_variants_array_is_correct() {
    assert_eq!(
        <ImplementedEnableExtension as strum::VariantArray>::VARIANTS,
        ImplementedEnableExtension::VARIANTS
    );
}

/// A variant of [`EnableExtension::Unimplemented`].
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub enum UnimplementedEnableExtension {
    /// Enables subgroup built-ins in all languages.
    ///
    /// In the WGSL standard, this corresponds to [`enable subgroups;`].
    ///
    /// [`enable subgroups;`]: https://www.w3.org/TR/WGSL/#extension-subgroups
    Subgroups,
}

impl UnimplementedEnableExtension {
    pub(crate) const fn tracking_issue_num(self) -> u16 {
        match self {
            Self::Subgroups => 5555,
        }
    }
}

#[test]
fn test_view_instancing_enable_extension() {
    let src = "enable view_instancing;\n@vertex fn vs(@builtin(view_index) vi: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(vi), 0.0, 0.0, 1.0); }";
    let module = crate::front::wgsl::parse_str(src).expect("enable view_instancing should parse");
    let mut validator = crate::valid::Validator::new(
        crate::valid::ValidationFlags::all(),
        crate::valid::Capabilities::MULTIVIEW,
    );
    validator
        .validate(&module)
        .expect("view_instancing shader should validate with MULTIVIEW");
}
