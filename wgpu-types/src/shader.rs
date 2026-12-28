use alloc::{borrow::Cow, string::String};

/// Describes how shader bound checks should be performed.
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ShaderRuntimeChecks {
    /// Enforce bounds checks in shaders, even if the underlying driver doesn't
    /// support doing so natively.
    ///
    /// When this is `true`, `wgpu` promises that shaders can only read or
    /// write the accessible region of a bindgroup's buffer bindings. If
    /// the underlying graphics platform cannot implement these bounds checks
    /// itself, `wgpu` will inject bounds checks before presenting the
    /// shader to the platform.
    ///
    /// When this is `false`, `wgpu` only enforces such bounds checks if the
    /// underlying platform provides a way to do so itself. `wgpu` does not
    /// itself add any bounds checks to generated shader code.
    ///
    /// Note that `wgpu` users may try to initialize only those portions of
    /// buffers that they anticipate might be read from. Passing `false` here
    /// may allow shaders to see wider regions of the buffers than expected,
    /// making such deferred initialization visible to the application.
    pub bounds_checks: bool,
    ///
    /// If false, the caller MUST ensure that all passed shaders do not contain any infinite loops.
    ///
    /// If it does, backend compilers MAY treat such a loop as unreachable code and draw
    /// conclusions about other safety-critical code paths. This option SHOULD NOT be disabled
    /// when running untrusted code.
    pub force_loop_bounding: bool,
    /// If false, the caller **MUST** ensure that in all passed shaders every function operating
    /// on a ray query must obey these rules (functions using wgsl naming)
    /// - `rayQueryInitialize` must have called before `rayQueryProceed` or `rayQueryGetCurrentTMax`
    /// - `rayQueryProceed` must have been called, returned true and have hit an AABB before
    ///   `rayQueryGenerateIntersection` is called
    /// - `rayQueryProceed` must have been called, returned true and have hit a triangle before
    ///   `rayQueryConfirmIntersection` is called
    /// - `rayQueryProceed` must have been called and have returned true before `rayQueryTerminate`,
    ///   `getCandidateHitVertexPositions` or `rayQueryGetCandidateIntersection` is called
    /// - `rayQueryProceed` must have been called and have returned false before `rayQueryGetCommittedIntersection`
    ///   or `getCommittedHitVertexPositions` are called
    /// - when calling `rayQueryInitialize`, the ray desc argument must not contain NaNs in any floating point
    ///   values and must not contain Infs in any component of `dir`, `origin`, `tmin`
    pub ray_query_initialization_tracking: bool,

    /// If false, task shaders will not validate that the mesh shader grid they dispatch is within legal limits.
    pub task_shader_dispatch_tracking: bool,

    /// If false, mesh shaders won't clamp the output primitives' vertex indices, which can lead to
    /// undefined behavior and arbitrary memory access.
    pub mesh_shader_primitive_indices_clamp: bool,

    /// If false, integer division and modulo operations will use raw instructions
    /// without guards against division by zero or signed integer overflow
    /// (`INT_MIN / -1`). The caller **MUST** ensure that all divisors are non-zero
    /// and that no signed overflow occurs.
    pub int_div_checks: bool,
}

impl ShaderRuntimeChecks {
    /// Creates a new configuration where the shader is fully checked.
    #[must_use]
    pub const fn checked() -> Self {
        Self::all(true)
    }

    /// Creates a new configuration where none of the checks are performed.
    #[must_use]
    pub const fn unchecked() -> Self {
        Self::all(false)
    }

    /// Creates a new configuration where all checks are enabled or disabled. To safely
    /// create a configuration with all checks enabled, use [`ShaderRuntimeChecks::checked`].
    #[must_use]
    pub const fn all(all_checks: bool) -> Self {
        Self {
            bounds_checks: all_checks,
            force_loop_bounding: all_checks,
            ray_query_initialization_tracking: all_checks,
            task_shader_dispatch_tracking: all_checks,
            mesh_shader_primitive_indices_clamp: all_checks,
            int_div_checks: all_checks,
        }
    }
}

impl Default for ShaderRuntimeChecks {
    fn default() -> Self {
        Self::checked()
    }
}

/// Describes a single entry point in a passthrough shader descriptor.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PassthroughShaderEntryPoint<'a> {
    /// The name of the entry point. Only used in validation and for GLSL or DXIL. In a module
    /// with Metal code, each entry point must have a different name.
    pub name: Cow<'a, str>,
    /// Number of workgroups in each dimension x, y and z. Only used for metal with
    /// compute-like shader stages.
    pub workgroup_size: (u32, u32, u32),
    /// The number of clip distances the entry point writes, from 0 to 8. On GL, that many clip
    /// distances are enabled for a vertex entry point.
    pub clip_distance_count: u32,
    /// The `(texture, sampler)` pairs the entry point samples together. On GL, each texture is
    /// bound with its sampler.
    pub texture_sampler_pairs: Cow<'a, [(crate::ResourceBinding, crate::ResourceBinding)]>,
    /// What Metal needs to run the entry point.
    pub metal: PassthroughMetalInfo<'a>,
    /// What GL needs to run the entry point.
    pub gl: PassthroughGlInfo<'a>,
}

/// What Metal needs to run a passthrough shader entry point.
///
/// wgpu trusts these values. If they do not match the shader, behavior is undefined.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PassthroughMetalInfo<'a> {
    /// The buffers whose byte sizes the entry point reads from its sizes buffer, in order. Each
    /// size is a `u32`. There can be at most `max_storage_buffers_per_shader_stage`.
    pub sized_buffers: Cow<'a, [crate::ResourceBinding]>,
    /// The byte length of each `[[threadgroup(n)]]` argument of a compute entry point, in order
    /// of `n`. There can be at most 31.
    pub threadgroup_memory_lengths: Cow<'a, [u32]>,
}

/// What GL needs to run a passthrough shader entry point.
///
/// wgpu trusts these values. If they do not match the shader, behavior is undefined.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PassthroughGlInfo<'a> {
    /// The name of each uniform block and sampler uniform, with the resource it is. For a sampler
    /// uniform, that is the texture it samples. Only used on devices that don't support
    /// `layout(binding = ...)`, which wgpu then sets by name.
    pub resource_names: Cow<'a, [(String, crate::ResourceBinding)]>,
    /// The uniforms that hold the entry point's immediate data.
    pub immediates: Cow<'a, [PassthroughGlImmediate]>,
}

/// A uniform that holds part of a GL passthrough shader's immediate data.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PassthroughGlImmediate {
    /// The name of the uniform, such as `_immediates_binding_vs.value`.
    pub name: String,
    /// The type of the uniform. Scalars and vectors of `f32`, `i32` or `u32`, and matrices of
    /// `f32`, are supported.
    pub ty: crate::GlslUniformType,
    /// The byte offset of the uniform's value in the immediate data.
    pub offset: u32,
}

/// The pipeline layout a passthrough shader module was compiled for.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PassthroughPipelineLayout<'a> {
    /// The entries of each bind group layout. An empty list means the group has none.
    pub bind_group_layouts: Cow<'a, [Cow<'a, [crate::BindGroupLayoutEntry]>]>,
    /// The number of bytes of immediate data the layout allocates.
    pub immediate_size: u32,
}

/// Descriptor for a shader module given by any of several sources.
/// These shaders are passed through directly to the underlying api.
/// At least one shader type that may be used by the backend must be `Some` or a panic is raised.
///
/// Resource slots depend on the pipeline layout, so a shader is only correct for the layout it
/// was compiled for.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CreateShaderModuleDescriptorPassthrough<'a, L> {
    /// Debug label of the shader module. This will show up in graphics debuggers for easy identification.
    pub label: L,
    /// The list of entry points and their corresponding workgroup sizes.
    pub entry_points: Cow<'a, [PassthroughShaderEntryPoint<'a>]>,
    /// The pipeline layout the shader was compiled for. Pipelines using the module must have an
    /// equal layout, explicit or derived: the same bind group layout entries in each group, and
    /// the same immediate size.
    pub layout: Option<PassthroughPipelineLayout<'a>>,

    /// Binary SPIR-V data, in 4-byte words.
    pub spirv: Option<Cow<'a, [u32]>>,
    /// Shader DXIL source.
    pub dxil: Option<Cow<'a, [u8]>>,
    /// Shader HLSL source.
    pub hlsl: Option<Cow<'a, str>>,
    /// Shader MetalLib source.
    pub metallib: Option<Cow<'a, [u8]>>,
    /// Shader MSL source.
    pub msl: Option<Cow<'a, str>>,
    /// Shader GLSL source (currently unused).
    pub glsl: Option<Cow<'a, str>>,
    /// Shader WGSL source.
    pub wgsl: Option<Cow<'a, str>>,
}

// This is so people don't have to fill in fields they don't use, like num_workgroups,
// entry_point, or other shader languages they didn't compile for
impl<'a, L: Default> Default for CreateShaderModuleDescriptorPassthrough<'a, L> {
    fn default() -> Self {
        Self {
            label: Default::default(),
            entry_points: Cow::Borrowed(&[]),
            layout: None,
            spirv: None,
            dxil: None,
            metallib: None,
            msl: None,
            hlsl: None,
            glsl: None,
            wgsl: None,
        }
    }
}

impl<'a, L> CreateShaderModuleDescriptorPassthrough<'a, L> {
    /// Takes a closure and maps the label of the shader module descriptor into another.
    pub fn map_label<K>(
        &self,
        fun: impl FnOnce(&L) -> K,
    ) -> CreateShaderModuleDescriptorPassthrough<'a, K> {
        CreateShaderModuleDescriptorPassthrough {
            label: fun(&self.label),
            entry_points: self.entry_points.clone(),
            layout: self.layout.clone(),
            spirv: self.spirv.clone(),
            metallib: self.metallib.clone(),
            dxil: self.dxil.clone(),
            msl: self.msl.clone(),
            hlsl: self.hlsl.clone(),
            glsl: self.glsl.clone(),
            wgsl: self.wgsl.clone(),
        }
    }

    #[cfg(feature = "trace")]
    /// Returns the source data for tracing purpose.
    pub fn trace_data(&self) -> &[u8] {
        if let Some(spirv) = &self.spirv {
            bytemuck::cast_slice(spirv)
        } else if let Some(metallib) = &self.metallib {
            metallib
        } else if let Some(msl) = &self.msl {
            msl.as_bytes()
        } else if let Some(dxil) = &self.dxil {
            dxil
        } else if let Some(hlsl) = &self.hlsl {
            hlsl.as_bytes()
        } else if let Some(glsl) = &self.glsl {
            glsl.as_bytes()
        } else if let Some(wgsl) = &self.wgsl {
            wgsl.as_bytes()
        } else {
            panic!("No binary data provided to `ShaderModuleDescriptorGeneric`")
        }
    }

    #[cfg(feature = "trace")]
    /// Returns the binary file extension for tracing purpose.
    pub fn trace_binary_ext(&self) -> &'static str {
        if self.spirv.is_some() {
            "spv"
        } else if self.metallib.is_some() {
            "metallib"
        } else if self.msl.is_some() {
            "metal"
        } else if self.dxil.is_some() {
            "dxil"
        } else if self.hlsl.is_some() {
            "hlsl"
        } else if self.glsl.is_some() {
            "glsl"
        } else if self.wgsl.is_some() {
            "wgsl"
        } else {
            panic!("No binary data provided to `ShaderModuleDescriptorGeneric`")
        }
    }
}
