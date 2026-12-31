use alloc::{
    boxed::Box,
    string::{String, ToString as _},
    sync::Arc,
    vec::Vec,
};
use core::{fmt, num::NonZeroU32};

use arrayvec::ArrayVec;
use hashbrown::hash_map::Entry;
use shader_io_deductions::{display_deductions_as_optional_list, MaxVertexShaderOutputDeduction};
use thiserror::Error;
use wgt::{
    error::{ErrorType, WebGpuError},
    BindGroupLayoutEntry, BindingType,
};

use crate::{
    command::ColorAttachmentError, device::bgl, pipeline::ColorStateError,
    resource::InvalidResourceError,
    validation::shader_io_deductions::MaxFragmentShaderInputDeduction, FastHashMap, FastHashSet,
};

pub mod shader_io_deductions;

#[derive(Debug)]
enum ResourceType {
    Buffer {
        minimum_binding_size: wgt::BufferSize,
    },
    Texture {
        dim: naga::ImageDimension,
        arrayed: bool,
        class: naga::ImageClass,
    },
    Sampler {
        comparison: bool,
    },
    AccelerationStructure {
        vertex_return: bool,
    },
}

#[derive(Clone, Debug)]
pub enum BindingTypeName {
    Buffer,
    Texture,
    Sampler,
    AccelerationStructure,
    ExternalTexture,
}

impl From<&ResourceType> for BindingTypeName {
    fn from(ty: &ResourceType) -> BindingTypeName {
        match ty {
            ResourceType::Buffer { .. } => BindingTypeName::Buffer,
            ResourceType::Texture {
                class: naga::ImageClass::External,
                ..
            } => BindingTypeName::ExternalTexture,
            ResourceType::Texture { .. } => BindingTypeName::Texture,
            ResourceType::Sampler { .. } => BindingTypeName::Sampler,
            ResourceType::AccelerationStructure { .. } => BindingTypeName::AccelerationStructure,
        }
    }
}

impl From<&BindingType> for BindingTypeName {
    fn from(ty: &BindingType) -> BindingTypeName {
        match ty {
            BindingType::Buffer { .. } => BindingTypeName::Buffer,
            BindingType::Texture { .. } => BindingTypeName::Texture,
            BindingType::StorageTexture { .. } => BindingTypeName::Texture,
            BindingType::Sampler { .. } => BindingTypeName::Sampler,
            BindingType::AccelerationStructure { .. } => BindingTypeName::AccelerationStructure,
            BindingType::ExternalTexture => BindingTypeName::ExternalTexture,
        }
    }
}

#[derive(Debug)]
struct Resource {
    #[allow(unused)]
    name: Option<String>,
    bind: naga::ResourceBinding,
    ty: ResourceType,
    class: naga::AddressSpace,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NumericDimension {
    Scalar,
    Vector(naga::VectorSize),
    Matrix(naga::VectorSize, naga::VectorSize),
}

impl fmt::Display for NumericDimension {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match *self {
            Self::Scalar => write!(f, ""),
            Self::Vector(size) => write!(f, "x{}", size as u8),
            Self::Matrix(columns, rows) => write!(f, "x{}{}", columns as u8, rows as u8),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NumericType {
    dim: NumericDimension,
    scalar: naga::Scalar,
}

impl fmt::Display for NumericType {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "{:?}{}{}",
            self.scalar.kind,
            self.scalar.width * 8,
            self.dim
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InterfaceVar {
    pub ty: NumericType,
    interpolation: Option<naga::Interpolation>,
    sampling: Option<naga::Sampling>,
    per_primitive: bool,
}

impl InterfaceVar {
    pub fn vertex_attribute(format: wgt::VertexFormat) -> Self {
        InterfaceVar {
            ty: NumericType::from_vertex_format(format),
            interpolation: None,
            sampling: None,
            per_primitive: false,
        }
    }
}

impl fmt::Display for InterfaceVar {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "{} interpolated as {:?} with sampling {:?}",
            self.ty, self.interpolation, self.sampling
        )
    }
}

/// An [inter-stage input or output value][io].
///
/// A value of this type describes one value produced by some shader entry
/// point, to be passed to the next pipeline stage.
///
/// [io]: https://www.w3.org/TR/WGSL/#stage-inputs-outputs
#[derive(Debug, Eq, PartialEq)]
enum Varying {
    /// A [user-defined input or output][uio].
    ///
    /// In WGSL, this is a value with a `@location` attribute. In Naga terms,
    /// these are the entry point's [`naga::Binding::Location`] inputs/outputs.
    ///
    /// [uio]: https://www.w3.org/TR/WGSL/#user-defined-inputs-outputs
    UserDefined { location: u32, iv: InterfaceVar },

    /// A [built-in input or output][bio].
    ///
    /// In WGSL, this is a value with a `@builtin` attribute.
    ///
    /// [bio]: https://www.w3.org/TR/WGSL/#builtin-inputs-outputs
    BuiltIn(BuiltIn),
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum BuiltIn {
    Position { invariant: bool },
    ViewIndex,
    BaseInstance,
    BaseVertex,
    ClipDistances { array_size: u32 },
    CullDistance,
    InstanceIndex,
    PointSize,
    VertexIndex,
    DrawIndex,
    FragDepth,
    PointCoord,
    FrontFacing,
    PrimitiveIndex,
    Barycentric { perspective: bool },
    SampleIndex,
    SampleMask,
    GlobalInvocationId,
    LocalInvocationId,
    LocalInvocationIndex,
    WorkGroupId,
    WorkGroupSize,
    NumWorkGroups,
    NumSubgroups,
    SubgroupId,
    SubgroupSize,
    SubgroupInvocationId,
    MeshTaskSize,
    CullPrimitive,
    PointIndex,
    LineIndices,
    TriangleIndices,
    VertexCount,
    Vertices,
    PrimitiveCount,
    Primitives,
    RayInvocationId,
    NumRayInvocations,
    InstanceCustomData,
    GeometryIndex,
    WorldRayOrigin,
    WorldRayDirection,
    ObjectRayOrigin,
    ObjectRayDirection,
    RayTmin,
    RayTCurrentMax,
    ObjectToWorld,
    WorldToObject,
    HitKind,
    HitBarycentrics,
}

impl BuiltIn {
    /// Convert a Naga built-in. [`naga::BuiltIn::ClipDistances`] needs an
    /// array size, so the caller must handle it.
    fn from_naga(built_in: naga::BuiltIn) -> Self {
        match built_in {
            naga::BuiltIn::Position { invariant } => BuiltIn::Position { invariant },
            naga::BuiltIn::ViewIndex => BuiltIn::ViewIndex,
            naga::BuiltIn::BaseInstance => BuiltIn::BaseInstance,
            naga::BuiltIn::BaseVertex => BuiltIn::BaseVertex,
            naga::BuiltIn::ClipDistances => unreachable!(),
            naga::BuiltIn::CullDistance => BuiltIn::CullDistance,
            naga::BuiltIn::InstanceIndex => BuiltIn::InstanceIndex,
            naga::BuiltIn::PointSize => BuiltIn::PointSize,
            naga::BuiltIn::VertexIndex => BuiltIn::VertexIndex,
            naga::BuiltIn::DrawIndex => BuiltIn::DrawIndex,
            naga::BuiltIn::FragDepth => BuiltIn::FragDepth,
            naga::BuiltIn::PointCoord => BuiltIn::PointCoord,
            naga::BuiltIn::FrontFacing => BuiltIn::FrontFacing,
            naga::BuiltIn::PrimitiveIndex => BuiltIn::PrimitiveIndex,
            naga::BuiltIn::Barycentric { perspective } => BuiltIn::Barycentric { perspective },
            naga::BuiltIn::SampleIndex => BuiltIn::SampleIndex,
            naga::BuiltIn::SampleMask => BuiltIn::SampleMask,
            naga::BuiltIn::GlobalInvocationId => BuiltIn::GlobalInvocationId,
            naga::BuiltIn::LocalInvocationId => BuiltIn::LocalInvocationId,
            naga::BuiltIn::LocalInvocationIndex => BuiltIn::LocalInvocationIndex,
            naga::BuiltIn::WorkGroupId => BuiltIn::WorkGroupId,
            naga::BuiltIn::WorkGroupSize => BuiltIn::WorkGroupSize,
            naga::BuiltIn::NumWorkGroups => BuiltIn::NumWorkGroups,
            naga::BuiltIn::NumSubgroups => BuiltIn::NumSubgroups,
            naga::BuiltIn::SubgroupId => BuiltIn::SubgroupId,
            naga::BuiltIn::SubgroupSize => BuiltIn::SubgroupSize,
            naga::BuiltIn::SubgroupInvocationId => BuiltIn::SubgroupInvocationId,
            naga::BuiltIn::MeshTaskSize => BuiltIn::MeshTaskSize,
            naga::BuiltIn::CullPrimitive => BuiltIn::CullPrimitive,
            naga::BuiltIn::PointIndex => BuiltIn::PointIndex,
            naga::BuiltIn::LineIndices => BuiltIn::LineIndices,
            naga::BuiltIn::TriangleIndices => BuiltIn::TriangleIndices,
            naga::BuiltIn::VertexCount => BuiltIn::VertexCount,
            naga::BuiltIn::Vertices => BuiltIn::Vertices,
            naga::BuiltIn::PrimitiveCount => BuiltIn::PrimitiveCount,
            naga::BuiltIn::Primitives => BuiltIn::Primitives,
            naga::BuiltIn::RayInvocationId => BuiltIn::RayInvocationId,
            naga::BuiltIn::NumRayInvocations => BuiltIn::NumRayInvocations,
            naga::BuiltIn::InstanceCustomData => BuiltIn::InstanceCustomData,
            naga::BuiltIn::GeometryIndex => BuiltIn::GeometryIndex,
            naga::BuiltIn::WorldRayOrigin => BuiltIn::WorldRayOrigin,
            naga::BuiltIn::WorldRayDirection => BuiltIn::WorldRayDirection,
            naga::BuiltIn::ObjectRayOrigin => BuiltIn::ObjectRayOrigin,
            naga::BuiltIn::ObjectRayDirection => BuiltIn::ObjectRayDirection,
            naga::BuiltIn::RayTmin => BuiltIn::RayTmin,
            naga::BuiltIn::RayTCurrentMax => BuiltIn::RayTCurrentMax,
            naga::BuiltIn::ObjectToWorld => BuiltIn::ObjectToWorld,
            naga::BuiltIn::WorldToObject => BuiltIn::WorldToObject,
            naga::BuiltIn::HitKind => BuiltIn::HitKind,
            naga::BuiltIn::HitBarycentrics => BuiltIn::HitBarycentrics,
        }
    }

    pub fn to_naga(&self) -> naga::BuiltIn {
        match self {
            &Self::Position { invariant } => naga::BuiltIn::Position { invariant },
            Self::ViewIndex => naga::BuiltIn::ViewIndex,
            Self::BaseInstance => naga::BuiltIn::BaseInstance,
            Self::BaseVertex => naga::BuiltIn::BaseVertex,
            Self::ClipDistances { .. } => naga::BuiltIn::ClipDistances,
            Self::CullDistance => naga::BuiltIn::CullDistance,
            Self::InstanceIndex => naga::BuiltIn::InstanceIndex,
            Self::PointSize => naga::BuiltIn::PointSize,
            Self::VertexIndex => naga::BuiltIn::VertexIndex,
            Self::DrawIndex => naga::BuiltIn::DrawIndex,
            Self::FragDepth => naga::BuiltIn::FragDepth,
            Self::PointCoord => naga::BuiltIn::PointCoord,
            Self::FrontFacing => naga::BuiltIn::FrontFacing,
            Self::PrimitiveIndex => naga::BuiltIn::PrimitiveIndex,
            Self::Barycentric { perspective } => naga::BuiltIn::Barycentric {
                perspective: *perspective,
            },
            Self::SampleIndex => naga::BuiltIn::SampleIndex,
            Self::SampleMask => naga::BuiltIn::SampleMask,
            Self::GlobalInvocationId => naga::BuiltIn::GlobalInvocationId,
            Self::LocalInvocationId => naga::BuiltIn::LocalInvocationId,
            Self::LocalInvocationIndex => naga::BuiltIn::LocalInvocationIndex,
            Self::WorkGroupId => naga::BuiltIn::WorkGroupId,
            Self::WorkGroupSize => naga::BuiltIn::WorkGroupSize,
            Self::NumWorkGroups => naga::BuiltIn::NumWorkGroups,
            Self::NumSubgroups => naga::BuiltIn::NumSubgroups,
            Self::SubgroupId => naga::BuiltIn::SubgroupId,
            Self::SubgroupSize => naga::BuiltIn::SubgroupSize,
            Self::SubgroupInvocationId => naga::BuiltIn::SubgroupInvocationId,
            Self::MeshTaskSize => naga::BuiltIn::MeshTaskSize,
            Self::CullPrimitive => naga::BuiltIn::CullPrimitive,
            Self::PointIndex => naga::BuiltIn::PointIndex,
            Self::LineIndices => naga::BuiltIn::LineIndices,
            Self::TriangleIndices => naga::BuiltIn::TriangleIndices,
            Self::VertexCount => naga::BuiltIn::VertexCount,
            Self::Vertices => naga::BuiltIn::Vertices,
            Self::PrimitiveCount => naga::BuiltIn::PrimitiveCount,
            Self::Primitives => naga::BuiltIn::Primitives,
            Self::RayInvocationId => naga::BuiltIn::RayInvocationId,
            Self::NumRayInvocations => naga::BuiltIn::NumRayInvocations,
            Self::InstanceCustomData => naga::BuiltIn::InstanceCustomData,
            Self::GeometryIndex => naga::BuiltIn::GeometryIndex,
            Self::WorldRayOrigin => naga::BuiltIn::WorldRayOrigin,
            Self::WorldRayDirection => naga::BuiltIn::WorldRayDirection,
            Self::ObjectRayOrigin => naga::BuiltIn::ObjectRayOrigin,
            Self::ObjectRayDirection => naga::BuiltIn::ObjectRayDirection,
            Self::RayTmin => naga::BuiltIn::RayTmin,
            Self::RayTCurrentMax => naga::BuiltIn::RayTCurrentMax,
            Self::ObjectToWorld => naga::BuiltIn::ObjectToWorld,
            Self::WorldToObject => naga::BuiltIn::WorldToObject,
            Self::HitKind => naga::BuiltIn::HitKind,
            Self::HitBarycentrics => naga::BuiltIn::HitBarycentrics,
        }
    }
}

#[derive(Debug)]
struct EntryPointMeshInfo {
    max_vertices: u32,
    max_primitives: u32,
    primitive_topology: wgt::PrimitiveTopology,
}

/// The [shader interface][si] of an entry point in a [`naga::Module`].
///
/// [si]: https://www.w3.org/TR/WGSL/#shader-interface
#[derive(Debug, Default)]
struct EntryPoint {
    /// The builtin and user-defined values passed to the entry point.
    ///
    /// In WGSL, these can be either passed directly as arguments or
    /// gathered up in structs that are passed; here, they are all
    /// flattened out.
    inputs: Vec<Varying>,

    /// The builtin and user-defined values returned by the entry point.
    ///
    /// In WGSL, a function either returns a single varying directly,
    /// or returns a struct of varyings; here, they are all flattened
    /// out.
    ///
    /// For mesh shaders, this also includes the vertex and primitive outputs.
    outputs: Vec<Varying>,

    /// This entry point's [resource interface][ri].
    ///
    /// This lists all the bound resources (that is, global variables with
    /// `@group` and `@binding` attributes) that this entry point statically
    /// uses.
    ///
    /// Handles here refer to elements of [`Interface::resources`].
    ///
    /// [ri]: https://www.w3.org/TR/WGSL/#resource-interface
    resources: Vec<naga::Handle<Resource>>,

    /// Pairs of (texture, sampler) handles that this entry point uses
    /// together.
    ///
    /// This is the same information that Naga provides in
    /// [`naga::valid::FunctionInfo::sampling_set`] (used for generating GLSL),
    /// but adjusted to use handles referring to [`Interface::resources`].
    sampling_pairs: FastHashSet<(naga::Handle<Resource>, naga::Handle<Resource>)>,

    /// This entry point's workgroup size, if it is a [compute-like] shader
    /// (`compute`, `task`, or `mesh`).
    ///
    /// For non-compute-like entry points, this is `[0, 0, 0]`.
    ///
    /// [compute-like]: naga::ShaderStage::compute_like
    workgroup_size: [u32; 3],

    /// Number of bytes needed for this entry point's `workgroup` globals.
    ///
    /// Since `Limits::max_compute_workgroup_storage_size` could, in principle,
    /// be as high as `u32::MAX`, this is a `u64` to represent values beyond
    /// that.
    workgroup_storage_size: u64,

    /// Indicates that the entry point uses dual source blending.
    dual_source_blending: bool,

    /// For task shaders and mesh shaders, the size of the task payload global
    /// they use to communicate.
    task_payload_size: Option<u32>,

    /// Additional information for mesh shader entry points.
    mesh_info: Option<EntryPointMeshInfo>,

    /// Size of the immediate data, and which slots this entry point uses.
    immediate_usage: naga::valid::ImmediateUsage,

    /// The payload for ray tracing, if this is a ray tracing stage.
    ray_tracing_payload: Option<RayTracingPayloadType>,
}

#[derive(Debug, Hash, PartialEq, Eq)]
struct EntryPointKey(naga::ShaderStage, String);

#[derive(Debug, Hash, PartialEq, Eq)]
struct EntryPointKeyRef<'a>(naga::ShaderStage, &'a str);

impl hashbrown::Equivalent<EntryPointKey> for EntryPointKeyRef<'_> {
    fn equivalent(&self, key: &EntryPointKey) -> bool {
        self.0 == key.0 && self.1 == key.1
    }
}

#[derive(Debug, PartialEq, Eq, Clone)]
/// An enum containing the types allowed in a ray tracing payload, to be
/// stored in the interface so various shaders can be checked that they
/// all have the same types. Roughly equal to naga's type inner, but without names,
pub enum RayTracingPayloadType {
    /// A single numeric type.
    Numeric(NumericType),
    /// A struct containing other payload types
    Struct {
        /// The members of the struct and their offset
        members: Vec<RayTracingPayloadMember>,
        /// The span of the struct
        span: u32,
    },
    /// An array containing other payload types
    Array {
        /// The type the array contains within itself
        inner: Box<RayTracingPayloadType>,
        /// The size of the array, (non-override, non-dynamic).
        size: NonZeroU32,
        /// The stride of each element in the array.
        stride: u32,
    },
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct RayTracingPayloadMember {
    offset: u32,
    ty: Box<RayTracingPayloadType>,
}

impl RayTracingPayloadType {
    pub fn from_naga(ty: &naga::TypeInner, module: &naga::Module) -> Option<Self> {
        Some(match ty {
            naga::TypeInner::Scalar(scalar) => Self::Numeric(NumericType {
                dim: NumericDimension::Scalar,
                scalar: *scalar,
            }),
            naga::TypeInner::Vector { size, scalar } => Self::Numeric(NumericType {
                dim: NumericDimension::Vector(*size),
                scalar: *scalar,
            }),
            naga::TypeInner::Matrix {
                columns,
                rows,
                scalar,
            } => Self::Numeric(NumericType {
                dim: NumericDimension::Matrix(*columns, *rows),
                scalar: *scalar,
            }),
            naga::TypeInner::Struct { members, span } => {
                let mut struct_members = Vec::with_capacity(members.len());

                for member in members {
                    let ty = &module.types[member.ty].inner;

                    struct_members.push(RayTracingPayloadMember {
                        offset: member.offset,
                        ty: Box::new(Self::from_naga(ty, module)?),
                    });
                }

                Self::Struct {
                    members: struct_members,
                    span: *span,
                }
            }
            naga::TypeInner::Array {
                base,
                size: naga::ArraySize::Constant(size),
                stride,
            } => {
                let ty = &module.types[*base].inner;

                Self::Array {
                    inner: Box::new(Self::from_naga(ty, module)?),
                    size: *size,
                    stride: *stride,
                }
            }
            _ => return None,
        })
    }
}

/// A summary of the [shader interfaces][si] of the entry points in a [`naga::Module`].
///
/// [si]: https://www.w3.org/TR/WGSL/#shader-interface
#[derive(Debug)]
pub struct Interface {
    /// A clone of the limits of the [`Device`] this module was created from.
    ///
    /// [`Interface::check_stage`] consults this for workgroup size checks.
    ///
    /// [`Device`]: crate::device::Device
    limits: wgt::Limits,

    /// All the resources the module cites as global variables.
    ///
    /// This lists all the module's bound resources: global variables with
    /// `@group` and `@binding` attributes.
    ///
    /// Fields of [`EntryPoint`] like [`resources`] and [`sampling_pairs`] refer to
    /// elements in this arena by [`naga::Handle`].
    ///
    /// [`resources`]: EntryPoint::resources
    /// [`sampling_pairs`]: EntryPoint::sampling_pairs
    resources: naga::Arena<Resource>,

    /// The shader interface of each [`naga::EntryPoint`] in the module.
    ///
    /// This table is keyed by (stage, name) pairs: [`naga::Module`]s are
    /// allowed to contain multiple entry points with the same name, as long as
    /// they are for different shader stages.
    entry_points: FastHashMap<EntryPointKey, EntryPoint>,
}

#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum BindingError {
    #[error("Binding is missing from the pipeline layout")]
    Missing,
    #[error("Visibility flags don't include the shader stage")]
    Invisible,
    #[error(
        "Type on the shader side ({shader:?}) does not match the pipeline binding ({binding:?})"
    )]
    WrongType {
        binding: BindingTypeName,
        shader: BindingTypeName,
    },
    #[error("Storage class {binding:?} doesn't match the shader {shader:?}")]
    WrongAddressSpace {
        binding: naga::AddressSpace,
        shader: naga::AddressSpace,
    },
    #[error("Address space {space:?} is not a valid Buffer address space")]
    WrongBufferAddressSpace { space: naga::AddressSpace },
    #[error("Buffer structure size {buffer_size}, added to one element of an unbound array, if it's the last field, ended up greater than the given `min_binding_size`, which is {min_binding_size}")]
    WrongBufferSize {
        buffer_size: wgt::BufferSize,
        min_binding_size: wgt::BufferSize,
    },
    #[error("View dimension {dim:?} (is array: {is_array}) doesn't match the binding {binding:?}")]
    WrongTextureViewDimension {
        dim: naga::ImageDimension,
        is_array: bool,
        binding: BindingType,
    },
    #[error("Texture class {binding:?} doesn't match the shader {shader:?}")]
    WrongTextureClass {
        binding: naga::ImageClass,
        shader: naga::ImageClass,
    },
    #[error("Comparison flag doesn't match the shader")]
    WrongSamplerComparison,
    #[error("Derived bind group layout type is not consistent between stages")]
    InconsistentlyDerivedType,
    #[error("Texture format {0:?} is not supported for storage use")]
    BadStorageFormat(wgt::TextureFormat),
}

impl WebGpuError for BindingError {
    fn webgpu_error_type(&self) -> ErrorType {
        ErrorType::Validation
    }
}

#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum FilteringError {
    #[error("Integer textures can't be sampled with a filtering sampler")]
    Integer,
    #[error("Non-filterable float textures can't be sampled with a filtering sampler")]
    Float,
}

impl WebGpuError for FilteringError {
    fn webgpu_error_type(&self) -> ErrorType {
        ErrorType::Validation
    }
}

#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum InputError {
    #[error("Input is not provided by the earlier stage in the pipeline")]
    Missing,
    #[error("Input type is not compatible with the provided {0}")]
    WrongType(NumericType),
    #[error("Input interpolation doesn't match provided {0:?}")]
    InterpolationMismatch(Option<naga::Interpolation>),
    #[error("Input sampling doesn't match provided {0:?}")]
    SamplingMismatch(Option<naga::Sampling>),
    #[error("Pipeline input has per_primitive={pipeline_input}, but shader expects per_primitive={shader}")]
    WrongPerPrimitive { pipeline_input: bool, shader: bool },
}

impl WebGpuError for InputError {
    fn webgpu_error_type(&self) -> ErrorType {
        ErrorType::Validation
    }
}

/// Errors in the interface description of a passthrough shader entry point.
#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum PassthroughInterfaceError {
    #[error("Entry points for stage {0:?} cannot be described")]
    UnsupportedStage(naga::ShaderStage),
    #[error("Varying at location {location} has {components} components, but must have 1 to 4")]
    InvalidVaryingComponents { location: u32, components: u8 },
    #[error("Varying at location {location} is listed more than once")]
    DuplicateLocation { location: u32 },
    #[error("Built-in {0:?} is listed more than once")]
    DuplicateBuiltIn(naga::BuiltIn),
    #[error("Built-in {built_in:?} cannot be {} of a {stage:?} entry point", if *output { "an output" } else { "an input" })]
    InvalidBuiltIn {
        built_in: naga::BuiltIn,
        stage: naga::ShaderStage,
        output: bool,
    },
    #[error("Built-in {0:?} requires a workgroup size of 1 in y and z")]
    MultiDimensionalSubgroupBuiltIn(naga::BuiltIn),
    #[error(
        "Varying at location {location} can only be per-primitive if it is a fragment shader input"
    )]
    InvalidPerPrimitive { location: u32 },
    #[error("Varying at location {location} has an interpolation or sampling that WGSL does not allow there")]
    InvalidInterpolation { location: u32 },
    #[error("Clip distance count {0} must be 1 to 8 if the outputs contain clip distances, and 0 otherwise")]
    InvalidClipDistanceCount(u32),
    #[error("Buffer binding {0:?} has no minimum binding size")]
    MissingMinBindingSize(naga::ResourceBinding),
    #[error(
        "Storage texture binding {binding:?} uses format {format:?}, which shaders cannot use"
    )]
    BadStorageFormat {
        binding: naga::ResourceBinding,
        format: wgt::TextureFormat,
    },
    #[error("Texture-sampler pair ({texture:?}, {sampler:?}) does not name a sampled texture and a sampler from the entry point's bindings")]
    InvalidSamplingPair {
        texture: naga::ResourceBinding,
        sampler: naga::ResourceBinding,
    },
    #[error("Blend sources must be two fragment outputs of the same type at location 0, with blend sources 0 and 1")]
    InvalidBlendSources,
    #[error("Immediate data range {range:?} is empty or ends past the immediate data size {size}")]
    InvalidImmediateDataRange {
        range: core::ops::Range<u32>,
        size: u32,
    },
    #[error("External texture binding {0:?} cannot be described")]
    ExternalTexture(naga::ResourceBinding),
    #[error("This entry point has no interface description, but other entry points of the module do. Describe all of a module's entry points or none.")]
    Undescribed,
    #[error("Metal threadgroup memory of {size} bytes exceeds the limit of {limit} bytes")]
    ThreadgroupMemoryTooLarge { size: u64, limit: u32 },
    #[error("GL immediate {name:?} has type {ty:?}, which is not supported")]
    UnsupportedGlImmediateType {
        name: String,
        ty: wgt::GlslUniformType,
    },
    #[error("GL immediate {name:?} at offset {offset} is not 4-byte aligned or ends past the immediate data size limit {limit}")]
    InvalidGlImmediateOffset {
        name: String,
        offset: u32,
        limit: u32,
    },
    #[error("There are {count} GL immediates, but at most {max} are allowed")]
    TooManyGlImmediates { count: usize, max: u32 },
    #[error("This vertex entry point reads vertex attributes, so on Metal it must give the vertex buffers it was compiled for")]
    MissingMetalVertexBuffers,
    #[error("There are {count} Metal threadgroup memory arguments, but at most {max} are allowed")]
    TooManyThreadgroupMemoryArguments { count: usize, max: usize },
    #[error("GL name {0:?} contains a NUL character")]
    InvalidGlName(String),
    #[error("Another entry point has the same name and stage")]
    DuplicateEntryPoint,
    #[error("Another entry point has the same name, which Metal does not allow")]
    DuplicateMetalEntryPointName,
    #[error("Immediate data size {size} exceeds the limit of {limit} bytes")]
    ImmediateDataTooLarge { size: u32, limit: u32 },
    #[error("There are {count} Metal sized buffers, but at most {max} are allowed")]
    TooManySizedBuffers { count: usize, max: u32 },
    #[error(
        "Binding {0:?} is a binding array in the module's layout, which descriptions cannot use"
    )]
    BindingArray(naga::ResourceBinding),
}

/// Errors produced when validating a programmable stage of a pipeline.
#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum StageError {
    #[error("Unable to find entry point {0:?}")]
    NoEntryPointWithName(String),
    #[error("Pipeline constants cannot be set for a passthrough entry point with an interface description")]
    PassthroughConstants,
    #[error("Unable to find entry point `{name}` for stage `{stage:?}`")]
    NoEntryPointWithNameForStage {
        name: String,
        stage: naga::ShaderStage,
    },
    #[error(
        "Unable to select an entry point: no entry points found in the provided shader module"
    )]
    NoEntryPoints,
    #[error("No entry point found for stage `{0:?}`")]
    NoEntryPointForStage(naga::ShaderStage),
    #[error(
        "Unable to select an entry point: \
        multiple entry points were found in the provided shader module, \
        but no entry point was specified"
    )]
    AmbiguousEntryPoint,
    #[error("More than one entry point present in module for stage `{0:?}`, entry point name must be provided")]
    AmbiguousEntryPointForStage(naga::ShaderStage),
    #[error(
        "Workgroup storage size {used} must be less than or equal to \
        `Limits::{limit_desc}` ({limit})"
    )]
    WorkgroupStorageSizeLimitExceeded {
        used: u64,
        limit: u32,
        limit_desc: &'static str,
    },
    #[error(transparent)]
    InvalidWorkgroupSize(#[from] InvalidWorkgroupSizeError),
    #[error("Shader global {0:?} is not available in the pipeline layout")]
    Binding(naga::ResourceBinding, #[source] BindingError),
    #[error("Unable to filter the texture ({texture:?}) by the sampler ({sampler:?})")]
    Filtering {
        texture: naga::ResourceBinding,
        sampler: naga::ResourceBinding,
        #[source]
        error: FilteringError,
    },
    #[error("Location[{location}] {var} is not provided by the previous stage outputs")]
    Input {
        location: wgt::ShaderLocation,
        var: InterfaceVar,
        #[source]
        error: InputError,
    },
    #[error(transparent)]
    InvalidResource(#[from] InvalidResourceError),
    #[error(
        "vertex shader output location Location[{location}] ({var}) exceeds the \
        `max_inter_stage_shader_variables` limit ({}, 0-based){}",
        // NOTE: Remember: the limit is 0-based for indices.
        limit - 1,
        display_deductions_as_optional_list(deductions, |d| d.for_location())
    )]
    VertexOutputLocationTooLarge {
        location: u32,
        var: InterfaceVar,
        limit: u32,
        deductions: Vec<MaxVertexShaderOutputDeduction>,
    },
    #[error(
        "found {num_found} user-defined vertex shader output variables, which exceeds the \
        `max_inter_stage_shader_variables` limit ({limit}){}",
        display_deductions_as_optional_list(deductions, |d| d.for_variables())
    )]
    TooManyUserDefinedVertexOutputs {
        num_found: u32,
        limit: u32,
        deductions: Vec<MaxVertexShaderOutputDeduction>,
    },
    #[error(
        "fragment shader input location Location[{location}] ({var}) exceeds the \
        `max_inter_stage_shader_variables` limit ({}, 0-based){}",
        // NOTE: Remember: the limit is 0-based for indices.
        limit - 1,
        // NOTE: WebGPU spec. validation for fragment inputs is expressed in terms of variables
        // (unlike vertex outputs), so we use `MaxFragmentShaderInputDeduction::for_variables` here
        // (and not a non-existent `for_locations`).
        display_deductions_as_optional_list(deductions, |d| d.for_variables())
    )]
    FragmentInputLocationTooLarge {
        location: u32,
        var: InterfaceVar,
        limit: u32,
        deductions: Vec<MaxFragmentShaderInputDeduction>,
    },
    #[error(
        "found {num_found} user-defined fragment shader input variables, which exceeds the \
        `max_inter_stage_shader_variables` limit ({limit}){}",
        display_deductions_as_optional_list(deductions, |d| d.for_variables())
    )]
    TooManyUserDefinedFragmentInputs {
        num_found: u32,
        limit: u32,
        deductions: Vec<MaxFragmentShaderInputDeduction>,
    },
    #[error(
        "Location[{location}] {var}'s index exceeds the `max_color_attachments` limit ({limit})"
    )]
    ColorAttachmentLocationTooLarge {
        location: u32,
        var: InterfaceVar,
        limit: u32,
    },
    #[error("Mesh shaders are limited to {limit} output vertices by `Limits::max_mesh_output_vertices`, but the shader has a maximum number of {value}")]
    TooManyMeshVertices { limit: u32, value: u32 },
    #[error("Mesh shaders are limited to {limit} output primitives by `Limits::max_mesh_output_primitives`, but the shader has a maximum number of {value}")]
    TooManyMeshPrimitives { limit: u32, value: u32 },
    #[error("Mesh or task shaders are limited to {limit} bytes of task payload by `Limits::max_task_payload_size`, but the shader has a task payload of size {value}")]
    TaskPayloadTooLarge { limit: u32, value: u32 },
    #[error("Mesh shader's task payload has size ({shader:?}), which doesn't match the payload declared in the task stage ({input:?})")]
    TaskPayloadMustMatch {
        input: Option<u32>,
        shader: Option<u32>,
    },
    #[error("Primitive index can only be used in a fragment shader if the preceding shader was a vertex shader or a mesh shader that writes to primitive index.")]
    InvalidPrimitiveIndex,
    #[error("If a mesh shader writes to primitive index, it must be read by the fragment shader.")]
    MissingPrimitiveIndex,
    #[error("DrawId cannot be used in a mesh shader in a pipeline with a task shader")]
    DrawIdError,
    #[error("Pipeline uses dual-source blending, but the shader does not support it")]
    InvalidDualSourceBlending,
    #[error("Fragment shader writes depth, but pipeline does not have a depth attachment")]
    MissingFragDepthAttachment,
    #[error("Per vertex fragment inputs can only be used in triangle primitive pipelines")]
    PerVertexNotTriangles,
    #[error("Mesh shader pipelines must have primitive topology of TriangleList, LineList or PointList, and this must match with what the mesh shader declares.")]
    MeshTopologyMismatch,
    #[error("Pipeline layout immediate size ({layout}) must be >= the required immediate size ({required}) of the shader entry point")]
    LayoutImmediateSize { layout: u32, required: u32 },
    #[error("Ray tracing payloads do not match.")]
    RayTracingPayloadMismatch,
}

impl WebGpuError for StageError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::Binding(_, e) => e.webgpu_error_type(),
            Self::InvalidResource(e) => e.webgpu_error_type(),
            Self::Filtering {
                texture: _,
                sampler: _,
                error,
            } => error.webgpu_error_type(),
            Self::Input {
                location: _,
                var: _,
                error,
            } => error.webgpu_error_type(),
            Self::WorkgroupStorageSizeLimitExceeded { .. }
            | Self::PassthroughConstants
            | Self::NoEntryPointWithName { .. }
            | Self::NoEntryPointWithNameForStage { .. }
            | Self::NoEntryPoints
            | Self::NoEntryPointForStage(_)
            | Self::AmbiguousEntryPoint
            | Self::AmbiguousEntryPointForStage(_)
            | Self::InvalidWorkgroupSize { .. }
            | Self::VertexOutputLocationTooLarge { .. }
            | Self::TooManyUserDefinedVertexOutputs { .. }
            | Self::FragmentInputLocationTooLarge { .. }
            | Self::TooManyUserDefinedFragmentInputs { .. }
            | Self::ColorAttachmentLocationTooLarge { .. }
            | Self::TooManyMeshVertices { .. }
            | Self::TooManyMeshPrimitives { .. }
            | Self::TaskPayloadTooLarge { .. }
            | Self::TaskPayloadMustMatch { .. }
            | Self::InvalidPrimitiveIndex
            | Self::MissingPrimitiveIndex
            | Self::DrawIdError
            | Self::InvalidDualSourceBlending
            | Self::MissingFragDepthAttachment
            | Self::PerVertexNotTriangles
            | Self::MeshTopologyMismatch
            | Self::LayoutImmediateSize { .. }
            | Self::RayTracingPayloadMismatch => ErrorType::Validation,
        }
    }
}

pub use wgpu_naga_bridge::map_storage_format_from_naga;
pub use wgpu_naga_bridge::map_storage_format_to_naga;

impl Resource {
    fn check_binding_use(&self, entry: &BindGroupLayoutEntry) -> Result<(), BindingError> {
        match self.ty {
            ResourceType::Buffer {
                minimum_binding_size,
            } => {
                let min_size = match entry.ty {
                    BindingType::Buffer {
                        ty,
                        has_dynamic_offset: _,
                        min_binding_size,
                    } => {
                        let class = match ty {
                            wgt::BufferBindingType::Uniform => naga::AddressSpace::Uniform,
                            wgt::BufferBindingType::Storage { read_only } => {
                                let mut naga_access = naga::StorageAccess::LOAD;
                                naga_access.set(naga::StorageAccess::STORE, !read_only);
                                naga::AddressSpace::Storage {
                                    access: naga_access,
                                }
                            }
                        };
                        if self.class != class {
                            return Err(BindingError::WrongAddressSpace {
                                binding: class,
                                shader: self.class,
                            });
                        }
                        min_binding_size
                    }
                    _ => {
                        return Err(BindingError::WrongType {
                            binding: (&entry.ty).into(),
                            shader: (&self.ty).into(),
                        })
                    }
                };
                match min_size {
                    Some(non_zero) if non_zero < minimum_binding_size => {
                        return Err(BindingError::WrongBufferSize {
                            buffer_size: minimum_binding_size,
                            min_binding_size: non_zero,
                        })
                    }
                    _ => (),
                }
            }
            ResourceType::Sampler { comparison } => match entry.ty {
                BindingType::Sampler(ty) => {
                    if (ty == wgt::SamplerBindingType::Comparison) != comparison {
                        return Err(BindingError::WrongSamplerComparison);
                    }
                }
                _ => {
                    return Err(BindingError::WrongType {
                        binding: (&entry.ty).into(),
                        shader: (&self.ty).into(),
                    })
                }
            },
            ResourceType::Texture {
                dim,
                arrayed,
                class: shader_class,
            } => {
                let view_dimension = match entry.ty {
                    BindingType::Texture { view_dimension, .. }
                    | BindingType::StorageTexture { view_dimension, .. } => view_dimension,
                    BindingType::ExternalTexture => wgt::TextureViewDimension::D2,
                    _ => {
                        return Err(BindingError::WrongTextureViewDimension {
                            dim,
                            is_array: false,
                            binding: entry.ty,
                        })
                    }
                };
                if arrayed {
                    match (dim, view_dimension) {
                        (naga::ImageDimension::D2, wgt::TextureViewDimension::D2Array) => (),
                        (naga::ImageDimension::Cube, wgt::TextureViewDimension::CubeArray) => (),
                        _ => {
                            return Err(BindingError::WrongTextureViewDimension {
                                dim,
                                is_array: true,
                                binding: entry.ty,
                            })
                        }
                    }
                } else {
                    match (dim, view_dimension) {
                        (naga::ImageDimension::D1, wgt::TextureViewDimension::D1) => (),
                        (naga::ImageDimension::D2, wgt::TextureViewDimension::D2) => (),
                        (naga::ImageDimension::D3, wgt::TextureViewDimension::D3) => (),
                        (naga::ImageDimension::Cube, wgt::TextureViewDimension::Cube) => (),
                        _ => {
                            return Err(BindingError::WrongTextureViewDimension {
                                dim,
                                is_array: false,
                                binding: entry.ty,
                            })
                        }
                    }
                }
                match entry.ty {
                    BindingType::Texture {
                        sample_type,
                        view_dimension: _,
                        multisampled: multi,
                    } => {
                        let binding_class = match sample_type {
                            wgt::TextureSampleType::Float { .. } => naga::ImageClass::Sampled {
                                kind: naga::ScalarKind::Float,
                                multi,
                            },
                            wgt::TextureSampleType::Sint => naga::ImageClass::Sampled {
                                kind: naga::ScalarKind::Sint,
                                multi,
                            },
                            wgt::TextureSampleType::Uint => naga::ImageClass::Sampled {
                                kind: naga::ScalarKind::Uint,
                                multi,
                            },
                            wgt::TextureSampleType::Depth => naga::ImageClass::Depth { multi },
                        };
                        if shader_class == binding_class {
                            Ok(())
                        } else {
                            Err(binding_class)
                        }
                    }
                    BindingType::StorageTexture {
                        access: wgt_binding_access,
                        format: wgt_binding_format,
                        view_dimension: _,
                    } => {
                        const LOAD_STORE: naga::StorageAccess =
                            naga::StorageAccess::LOAD.union(naga::StorageAccess::STORE);
                        let binding_format = map_storage_format_to_naga(wgt_binding_format)
                            .ok_or(BindingError::BadStorageFormat(wgt_binding_format))?;
                        let binding_access = match wgt_binding_access {
                            wgt::StorageTextureAccess::ReadOnly => naga::StorageAccess::LOAD,
                            wgt::StorageTextureAccess::WriteOnly => naga::StorageAccess::STORE,
                            wgt::StorageTextureAccess::ReadWrite => LOAD_STORE,
                            wgt::StorageTextureAccess::Atomic => {
                                naga::StorageAccess::ATOMIC | LOAD_STORE
                            }
                        };
                        match shader_class {
                            // Formats must match exactly. A write-only shader (but not a
                            // read-only shader) is compatible with a read-write binding.
                            naga::ImageClass::Storage {
                                format: shader_format,
                                access: shader_access,
                            } if shader_format == binding_format
                                && (shader_access == binding_access
                                    || shader_access == naga::StorageAccess::STORE
                                        && binding_access == LOAD_STORE) =>
                            {
                                Ok(())
                            }
                            _ => Err(naga::ImageClass::Storage {
                                format: binding_format,
                                access: binding_access,
                            }),
                        }
                    }
                    BindingType::ExternalTexture => {
                        let binding_class = naga::ImageClass::External;
                        if shader_class == binding_class {
                            Ok(())
                        } else {
                            Err(binding_class)
                        }
                    }
                    _ => {
                        return Err(BindingError::WrongType {
                            binding: (&entry.ty).into(),
                            shader: (&self.ty).into(),
                        })
                    }
                }
                .map_err(|binding_class| BindingError::WrongTextureClass {
                    binding: binding_class,
                    shader: shader_class,
                })?;
            }
            ResourceType::AccelerationStructure { vertex_return } => match entry.ty {
                BindingType::AccelerationStructure {
                    vertex_return: entry_vertex_return,
                } if vertex_return == entry_vertex_return => (),
                _ => {
                    return Err(BindingError::WrongType {
                        binding: (&entry.ty).into(),
                        shader: (&self.ty).into(),
                    })
                }
            },
        };

        Ok(())
    }

    fn derive_binding_type(
        &self,
        is_reffed_by_sampler_in_entrypoint: bool,
    ) -> Result<BindingType, BindingError> {
        Ok(match self.ty {
            ResourceType::Buffer {
                minimum_binding_size,
            } => BindingType::Buffer {
                ty: match self.class {
                    naga::AddressSpace::Uniform => wgt::BufferBindingType::Uniform,
                    naga::AddressSpace::Storage { access } => wgt::BufferBindingType::Storage {
                        read_only: access == naga::StorageAccess::LOAD,
                    },
                    _ => return Err(BindingError::WrongBufferAddressSpace { space: self.class }),
                },
                has_dynamic_offset: false,
                min_binding_size: Some(minimum_binding_size),
            },
            ResourceType::Sampler { comparison } => BindingType::Sampler(if comparison {
                wgt::SamplerBindingType::Comparison
            } else {
                wgt::SamplerBindingType::Filtering
            }),
            ResourceType::Texture {
                dim,
                arrayed,
                class,
            } => {
                let view_dimension = match dim {
                    naga::ImageDimension::D1 => wgt::TextureViewDimension::D1,
                    naga::ImageDimension::D2 if arrayed => wgt::TextureViewDimension::D2Array,
                    naga::ImageDimension::D2 => wgt::TextureViewDimension::D2,
                    naga::ImageDimension::D3 => wgt::TextureViewDimension::D3,
                    naga::ImageDimension::Cube if arrayed => wgt::TextureViewDimension::CubeArray,
                    naga::ImageDimension::Cube => wgt::TextureViewDimension::Cube,
                };
                match class {
                    naga::ImageClass::Sampled { multi, kind } => BindingType::Texture {
                        sample_type: match kind {
                            naga::ScalarKind::Float => wgt::TextureSampleType::Float {
                                filterable: is_reffed_by_sampler_in_entrypoint,
                            },
                            naga::ScalarKind::Sint => wgt::TextureSampleType::Sint,
                            naga::ScalarKind::Uint => wgt::TextureSampleType::Uint,
                            naga::ScalarKind::AbstractInt
                            | naga::ScalarKind::AbstractFloat
                            | naga::ScalarKind::Bool => unreachable!(),
                        },
                        view_dimension,
                        multisampled: multi,
                    },
                    naga::ImageClass::Depth { multi } => BindingType::Texture {
                        sample_type: wgt::TextureSampleType::Depth,
                        view_dimension,
                        multisampled: multi,
                    },
                    naga::ImageClass::Storage { format, access } => BindingType::StorageTexture {
                        access: {
                            const LOAD_STORE: naga::StorageAccess =
                                naga::StorageAccess::LOAD.union(naga::StorageAccess::STORE);
                            match access {
                                naga::StorageAccess::LOAD => wgt::StorageTextureAccess::ReadOnly,
                                naga::StorageAccess::STORE => wgt::StorageTextureAccess::WriteOnly,
                                LOAD_STORE => wgt::StorageTextureAccess::ReadWrite,
                                _ if access.contains(naga::StorageAccess::ATOMIC) => {
                                    wgt::StorageTextureAccess::Atomic
                                }
                                _ => unreachable!(),
                            }
                        },
                        view_dimension,
                        format: {
                            let f = map_storage_format_from_naga(format);
                            let original = map_storage_format_to_naga(f)
                                .ok_or(BindingError::BadStorageFormat(f))?;
                            debug_assert_eq!(format, original);
                            f
                        },
                    },
                    naga::ImageClass::External => BindingType::ExternalTexture,
                }
            }
            ResourceType::AccelerationStructure { vertex_return } => {
                BindingType::AccelerationStructure { vertex_return }
            }
        })
    }
}

impl NumericType {
    fn from_vertex_format(format: wgt::VertexFormat) -> Self {
        use naga::{Scalar, VectorSize as Vs};
        use wgt::VertexFormat as Vf;

        let (dim, scalar) = match format {
            Vf::Uint8 | Vf::Uint16 | Vf::Uint32 => (NumericDimension::Scalar, Scalar::U32),
            Vf::Uint8x2 | Vf::Uint16x2 | Vf::Uint32x2 => {
                (NumericDimension::Vector(Vs::Bi), Scalar::U32)
            }
            Vf::Uint32x3 => (NumericDimension::Vector(Vs::Tri), Scalar::U32),
            Vf::Uint8x4 | Vf::Uint16x4 | Vf::Uint32x4 => {
                (NumericDimension::Vector(Vs::Quad), Scalar::U32)
            }
            Vf::Sint8 | Vf::Sint16 | Vf::Sint32 => (NumericDimension::Scalar, Scalar::I32),
            Vf::Sint8x2 | Vf::Sint16x2 | Vf::Sint32x2 => {
                (NumericDimension::Vector(Vs::Bi), Scalar::I32)
            }
            Vf::Sint32x3 => (NumericDimension::Vector(Vs::Tri), Scalar::I32),
            Vf::Sint8x4 | Vf::Sint16x4 | Vf::Sint32x4 => {
                (NumericDimension::Vector(Vs::Quad), Scalar::I32)
            }
            Vf::Unorm8 | Vf::Unorm16 | Vf::Snorm8 | Vf::Snorm16 | Vf::Float16 | Vf::Float32 => {
                (NumericDimension::Scalar, Scalar::F32)
            }
            Vf::Unorm8x2
            | Vf::Snorm8x2
            | Vf::Unorm16x2
            | Vf::Snorm16x2
            | Vf::Float16x2
            | Vf::Float32x2 => (NumericDimension::Vector(Vs::Bi), Scalar::F32),
            Vf::Float32x3 => (NumericDimension::Vector(Vs::Tri), Scalar::F32),
            Vf::Unorm8x4
            | Vf::Snorm8x4
            | Vf::Unorm16x4
            | Vf::Snorm16x4
            | Vf::Float16x4
            | Vf::Float32x4
            | Vf::Unorm10_10_10_2
            | Vf::Unorm8x4Bgra
            | Vf::Snorm10_10_10_2 => (NumericDimension::Vector(Vs::Quad), Scalar::F32),
            Vf::Float64 => (NumericDimension::Scalar, Scalar::F64),
            Vf::Float64x2 => (NumericDimension::Vector(Vs::Bi), Scalar::F64),
            Vf::Float64x3 => (NumericDimension::Vector(Vs::Tri), Scalar::F64),
            Vf::Float64x4 => (NumericDimension::Vector(Vs::Quad), Scalar::F64),
        };

        NumericType {
            dim,
            //Note: Shader always sees data as int, uint, or float.
            // It doesn't know if the original is normalized in a tighter form.
            scalar,
        }
    }

    fn from_texture_format(format: wgt::TextureFormat) -> Self {
        use naga::{Scalar, VectorSize as Vs};
        use wgt::TextureFormat as Tf;

        let (dim, scalar) = match format {
            Tf::R8Unorm | Tf::R8Snorm | Tf::R16Float | Tf::R32Float => {
                (NumericDimension::Scalar, Scalar::F32)
            }
            Tf::R8Uint | Tf::R16Uint | Tf::R32Uint => (NumericDimension::Scalar, Scalar::U32),
            Tf::R8Sint | Tf::R16Sint | Tf::R32Sint => (NumericDimension::Scalar, Scalar::I32),
            Tf::Rg8Unorm | Tf::Rg8Snorm | Tf::Rg16Float | Tf::Rg32Float => {
                (NumericDimension::Vector(Vs::Bi), Scalar::F32)
            }
            Tf::R64Uint => (NumericDimension::Scalar, Scalar::U64),
            Tf::Rg8Uint | Tf::Rg16Uint | Tf::Rg32Uint => {
                (NumericDimension::Vector(Vs::Bi), Scalar::U32)
            }
            Tf::Rg8Sint | Tf::Rg16Sint | Tf::Rg32Sint => {
                (NumericDimension::Vector(Vs::Bi), Scalar::I32)
            }
            Tf::R16Snorm | Tf::R16Unorm => (NumericDimension::Scalar, Scalar::F32),
            Tf::Rg16Snorm | Tf::Rg16Unorm => (NumericDimension::Vector(Vs::Bi), Scalar::F32),
            Tf::Rgba16Snorm | Tf::Rgba16Unorm => (NumericDimension::Vector(Vs::Quad), Scalar::F32),
            Tf::Rgba8Unorm
            | Tf::Rgba8UnormSrgb
            | Tf::Rgba8Snorm
            | Tf::Bgra8Unorm
            | Tf::Bgra8UnormSrgb
            | Tf::Rgb10a2Unorm
            | Tf::Rgba16Float
            | Tf::Rgba32Float => (NumericDimension::Vector(Vs::Quad), Scalar::F32),
            Tf::Rgba8Uint | Tf::Rgba16Uint | Tf::Rgba32Uint | Tf::Rgb10a2Uint => {
                (NumericDimension::Vector(Vs::Quad), Scalar::U32)
            }
            Tf::Rgba8Sint | Tf::Rgba16Sint | Tf::Rgba32Sint => {
                (NumericDimension::Vector(Vs::Quad), Scalar::I32)
            }
            Tf::Rg11b10Ufloat => (NumericDimension::Vector(Vs::Tri), Scalar::F32),
            Tf::Stencil8
            | Tf::Depth16Unorm
            | Tf::Depth32Float
            | Tf::Depth32FloatStencil8
            | Tf::Depth24Plus
            | Tf::Depth24PlusStencil8 => {
                panic!("Unexpected depth format")
            }
            Tf::NV12 => panic!("Unexpected nv12 format"),
            Tf::P010 => panic!("Unexpected p010 format"),
            Tf::Rgb9e5Ufloat => (NumericDimension::Vector(Vs::Tri), Scalar::F32),
            Tf::Bc1RgbaUnorm
            | Tf::Bc1RgbaUnormSrgb
            | Tf::Bc2RgbaUnorm
            | Tf::Bc2RgbaUnormSrgb
            | Tf::Bc3RgbaUnorm
            | Tf::Bc3RgbaUnormSrgb
            | Tf::Bc7RgbaUnorm
            | Tf::Bc7RgbaUnormSrgb
            | Tf::Etc2Rgb8A1Unorm
            | Tf::Etc2Rgb8A1UnormSrgb
            | Tf::Etc2Rgba8Unorm
            | Tf::Etc2Rgba8UnormSrgb => (NumericDimension::Vector(Vs::Quad), Scalar::F32),
            Tf::Bc4RUnorm | Tf::Bc4RSnorm | Tf::EacR11Unorm | Tf::EacR11Snorm => {
                (NumericDimension::Scalar, Scalar::F32)
            }
            Tf::Bc5RgUnorm | Tf::Bc5RgSnorm | Tf::EacRg11Unorm | Tf::EacRg11Snorm => {
                (NumericDimension::Vector(Vs::Bi), Scalar::F32)
            }
            Tf::Bc6hRgbUfloat | Tf::Bc6hRgbFloat | Tf::Etc2Rgb8Unorm | Tf::Etc2Rgb8UnormSrgb => {
                (NumericDimension::Vector(Vs::Tri), Scalar::F32)
            }
            Tf::Astc {
                block: _,
                channel: _,
            } => (NumericDimension::Vector(Vs::Quad), Scalar::F32),
        };

        NumericType {
            dim,
            //Note: Shader always sees data as int, uint, or float.
            // It doesn't know if the original is normalized in a tighter form.
            scalar,
        }
    }

    fn compatible_with_shader_output(self, shader: NumericType) -> bool {
        if self.scalar.kind != shader.scalar.kind {
            return false;
        }
        match (self.dim, shader.dim) {
            (NumericDimension::Scalar, NumericDimension::Scalar) => true,
            (NumericDimension::Scalar, NumericDimension::Vector(_)) => true,
            (NumericDimension::Vector(s0), NumericDimension::Vector(s1)) => s0 <= s1,
            (NumericDimension::Matrix(c0, r0), NumericDimension::Matrix(c1, r1)) => {
                c0 == c1 && r0 == r1
            }
            _ => false,
        }
    }
}

/// Return true if the fragment `format` is covered by the provided `output`.
pub fn check_color_attachment_compatibility(
    state: &wgt::ColorTargetState,
    output_ty: NumericType,
) -> Result<(), ColorStateError> {
    let pipeline_ty = NumericType::from_texture_format(state.format);
    if !pipeline_ty.compatible_with_shader_output(output_ty) {
        return Err(ColorStateError::IncompatibleFormat {
            pipeline: pipeline_ty,
            shader: output_ty,
        });
    }
    if let Some(blend) = state.blend {
        for (factor, name) in [
            (blend.color.src_factor, "source"),
            (blend.color.dst_factor, "destination"),
        ] {
            if factor.uses_source_alpha()
                && output_ty.dim != NumericDimension::Vector(naga::VectorSize::Quad)
            {
                return Err(ColorStateError::InvalidAlphaBlend {
                    which: name,
                    factor,
                });
            }
        }
    }

    Ok(())
}

pub enum BindingLayoutSource {
    /// The binding layout is derived from the pipeline layout.
    ///
    /// This will be filled in by the shader binding validation, as it iterates the shader's interfaces.
    Derived(Box<ArrayVec<bgl::EntryMap, { hal::MAX_BIND_GROUPS }>>),
    /// The binding layout is provided by the user in BGLs.
    ///
    /// This will be validated against the shader's interfaces.
    Provided(Arc<crate::binding_model::PipelineLayout>),
}

impl BindingLayoutSource {
    pub fn new_derived(limits: &wgt::Limits) -> Self {
        let mut array = ArrayVec::new();
        for _ in 0..limits.max_bind_groups {
            array.push(Default::default());
        }
        BindingLayoutSource::Derived(Box::new(array))
    }
}

/// Resource usage accumulated across all of a pipeline's stages.
pub struct PipelineResources {
    pub layout: BindingLayoutSource,
    pub minimum_binding_sizes: FastHashMap<naga::ResourceBinding, wgt::BufferSize>,
    pub immediates: naga::valid::ImmediateUsage,
}

impl PipelineResources {
    pub fn new(layout: BindingLayoutSource) -> Self {
        Self {
            layout,
            minimum_binding_sizes: FastHashMap::default(),
            immediates: Default::default(),
        }
    }
}

/// Summary of one shader stage's outputs, presented as inputs to the next stage.
///
/// Each stage in a pipeline produces one of these values, to be validated
/// against the input requirements of the pipeline's next stage.
#[derive(Debug, Clone, Default)]
pub struct StageIo {
    /// The prior stage's [`Varying::UserDefined`] outputs.
    pub varyings: FastHashMap<wgt::ShaderLocation, InterfaceVar>,

    /// If the prior stage was a task shader, the size of its payload global.
    ///
    /// This must match the mesh shader's payload global.
    pub task_payload_size: Option<u32>,

    /// If the prior was a mesh shader, whether it output
    /// [`BuiltIn::PrimitiveIndex`].
    ///
    /// In a mesh pipeline on DX12, the mesh shader and fragment shader must
    /// agree on whether `PrimitiveIndex` is passed between them.
    ///
    /// This is `None` if the prior stage was not a mesh shader.
    pub primitive_index: Option<bool>,
    pub ray_tracing_payload: Option<RayTracingPayloadType>,
}

impl Interface {
    /// Build some entry point's list of inputs or outputs.
    ///
    /// Given `ty` and `binding` that describe an entry point's argument or
    /// return value, figure out which builtins or locations are involved and
    /// add them to `list`, which is either [`EntryPoint::inputs`] or
    /// [`EntryPoint::outputs`].
    ///
    /// - If `ty` is a struct type, visit its members to find
    ///   individual bindings, and add them to `list`.
    ///
    /// - Otherwise, `binding` must be `Some(b)` where `b` describes a
    ///   binding's builtin or location, and `ty` gives its type. Add
    ///   this binding to `list`.
    fn populate(
        list: &mut Vec<Varying>,
        binding: Option<&naga::Binding>,
        ty: naga::Handle<naga::Type>,
        arena: &naga::UniqueArena<naga::Type>,
    ) {
        let numeric_ty = match arena[ty].inner {
            naga::TypeInner::Scalar(scalar) => NumericType {
                dim: NumericDimension::Scalar,
                scalar,
            },
            naga::TypeInner::Vector { size, scalar } => NumericType {
                dim: NumericDimension::Vector(size),
                scalar,
            },
            naga::TypeInner::Matrix {
                columns,
                rows,
                scalar,
            } => NumericType {
                dim: NumericDimension::Matrix(columns, rows),
                scalar,
            },
            naga::TypeInner::Struct { ref members, .. } => {
                for member in members {
                    Self::populate(list, member.binding.as_ref(), member.ty, arena);
                }
                return;
            }
            naga::TypeInner::Array { base, size, stride }
                if matches!(
                    binding,
                    Some(naga::Binding::BuiltIn(naga::BuiltIn::ClipDistances)),
                ) =>
            {
                // NOTE: We should already have validated these in `naga`.
                debug_assert_eq!(
                    &arena[base].inner,
                    &naga::TypeInner::Scalar(naga::Scalar::F32)
                );
                debug_assert_eq!(stride, 4);

                let naga::ArraySize::Constant(array_size) = size else {
                    // NOTE: Based on the
                    // [spec](https://gpuweb.github.io/gpuweb/wgsl/#fixed-footprint-types):
                    //
                    // > The only valid use of a fixed-size array with an element count that is an
                    // > override-expression that is not a const-expression is as a memory view in
                    // > the workgroup address space.
                    unreachable!("non-constant array size for `clip_distances`")
                };
                let array_size = array_size.get();

                list.push(Varying::BuiltIn(BuiltIn::ClipDistances { array_size }));
                return;
            }
            ref other => {
                log::error!("Unexpected varying type: {other:?}");
                return;
            }
        };

        let varying = match binding {
            Some(&naga::Binding::Location {
                location,
                interpolation,
                sampling,
                per_primitive,
                blend_src: _,
            }) => Varying::UserDefined {
                location,
                iv: InterfaceVar {
                    ty: numeric_ty,
                    interpolation,
                    sampling,
                    per_primitive,
                },
            },
            Some(&naga::Binding::BuiltIn(built_in)) => {
                Varying::BuiltIn(BuiltIn::from_naga(built_in))
            }
            None => {
                log::error!("Missing binding for a varying");
                return;
            }
        };
        list.push(varying);
    }

    /// Construct an [`Interface`] value describing `module`.
    ///
    /// The `info` argument must be the results from validating `module`, and
    /// `limits` must be the limits for the device that we will use to create
    /// this shader module.
    pub fn new(module: &naga::Module, info: &naga::valid::ModuleInfo, limits: wgt::Limits) -> Self {
        let mut resources = naga::Arena::new();
        let mut resource_mapping = FastHashMap::default();
        for (var_handle, var) in module.global_variables.iter() {
            let Some(bind) = var.binding else { continue };

            let naga_ty = &module.types[var.ty].inner;

            let inner_ty = match *naga_ty {
                naga::TypeInner::BindingArray { base, .. } => &module.types[base].inner,
                ref ty => ty,
            };

            let ty = match *inner_ty {
                naga::TypeInner::Image {
                    dim,
                    arrayed,
                    class,
                } => ResourceType::Texture {
                    dim,
                    arrayed,
                    class,
                },
                naga::TypeInner::Sampler { comparison } => ResourceType::Sampler { comparison },
                naga::TypeInner::AccelerationStructure { vertex_return } => {
                    ResourceType::AccelerationStructure { vertex_return }
                }
                ref other => ResourceType::Buffer {
                    minimum_binding_size: wgt::BufferSize::new(other.size(module.to_ctx()) as u64)
                        .unwrap(),
                },
            };
            let handle = resources.append(
                Resource {
                    name: var.name.clone(),
                    bind,
                    ty,
                    class: var.space,
                },
                Default::default(),
            );
            resource_mapping.insert(var_handle, handle);
        }

        let mut entry_points = FastHashMap::default();
        entry_points.reserve(module.entry_points.len());
        for (index, entry_point) in module.entry_points.iter().enumerate() {
            let func_info = info.get_entry_point(index);
            let mut ep = EntryPoint::default();
            for arg in entry_point.function.arguments.iter() {
                Self::populate(&mut ep.inputs, arg.binding.as_ref(), arg.ty, &module.types);
            }
            if let Some(ref result) = entry_point.function.result {
                Self::populate(
                    &mut ep.outputs,
                    result.binding.as_ref(),
                    result.ty,
                    &module.types,
                );
            }

            let mut workgroup_storage_size = 0u64;
            for (var_handle, var) in module.global_variables.iter() {
                let usage = func_info[var_handle];
                if !usage.is_empty() {
                    if var.binding.is_some() {
                        ep.resources.push(resource_mapping[&var_handle]);
                    }
                    if var.space == naga::AddressSpace::WorkGroup {
                        let size = module.types[var.ty].inner.size(module.to_ctx());
                        workgroup_storage_size = workgroup_storage_size
                            .saturating_add(u64::from(size).next_multiple_of(16));
                    }
                }
            }
            ep.workgroup_storage_size = workgroup_storage_size;

            for key in func_info.sampling_set.iter() {
                ep.sampling_pairs
                    .insert((resource_mapping[&key.image], resource_mapping[&key.sampler]));
            }
            ep.dual_source_blending = func_info.dual_source_blending;
            ep.workgroup_size = entry_point.workgroup_size;

            // Find the used immediates. Naga should have validated that
            // at most one immediate is used by the entry point.
            let mut used_immediates = module
                .global_variables
                .iter()
                .filter(|&(_, var)| var.space == naga::AddressSpace::Immediate)
                .map(|(handle, _)| handle)
                .filter(|&handle| !func_info[handle].is_empty());
            ep.immediate_usage = used_immediates
                .next()
                .map(|handle| {
                    naga::valid::ImmediateUsage::from_type(
                        &module.types[module.global_variables[handle].ty].inner,
                        &module.types,
                        module.to_ctx(),
                    )
                })
                .unwrap_or_default();
            assert!(used_immediates.next().is_none());

            if let Some(task_payload) = entry_point.task_payload {
                ep.task_payload_size = Some(
                    module.types[module.global_variables[task_payload].ty]
                        .inner
                        .size(module.to_ctx()),
                );
            }
            if let Some(ref mesh_info) = entry_point.mesh_info {
                ep.mesh_info = Some(EntryPointMeshInfo {
                    max_vertices: mesh_info.max_vertices,
                    max_primitives: mesh_info.max_primitives,
                    primitive_topology: match mesh_info.topology {
                        naga::MeshOutputTopology::Triangles => wgt::PrimitiveTopology::TriangleList,
                        naga::MeshOutputTopology::Lines => wgt::PrimitiveTopology::LineList,
                        naga::MeshOutputTopology::Points => wgt::PrimitiveTopology::PointList,
                    },
                });
                Self::populate(
                    &mut ep.outputs,
                    None,
                    mesh_info.vertex_output_type,
                    &module.types,
                );
                Self::populate(
                    &mut ep.outputs,
                    None,
                    mesh_info.primitive_output_type,
                    &module.types,
                );
            }

            // Set the payload if there is an incoming payload set and it is a shader that should have one.
            if matches!(
                entry_point.stage,
                naga::ShaderStage::ClosestHit | naga::ShaderStage::AnyHit | naga::ShaderStage::Miss
            ) {
                let ray_payload = entry_point
                    .incoming_ray_payload
                    .expect("these stages must have an incoming payload");
                let ty = module.global_variables[ray_payload].ty;

                ep.ray_tracing_payload = Some(
                    RayTracingPayloadType::from_naga(&module.types[ty].inner, module)
                        .expect("naga should already validate invalid payloads out!"),
                );
            }
            // Or if a payload global variable is used and it is a ray gen shader which doesn't have incoming
            // payloads. This may not have a payload if it dispatches no trace rays which should be fine
            else if matches!(entry_point.stage, naga::ShaderStage::RayGeneration) {
                for (handle, gv) in module.global_variables.iter() {
                    if !func_info[handle].is_empty() && gv.space == naga::AddressSpace::RayPayload {
                        ep.ray_tracing_payload = Some(
                            RayTracingPayloadType::from_naga(&module.types[gv.ty].inner, module)
                                .expect("naga should already validate invalid payloads out!"),
                        );
                    }
                }
            }

            entry_points.insert(
                EntryPointKey(entry_point.stage, entry_point.name.clone()),
                ep,
            );
        }

        Self {
            limits,
            resources,
            entry_points,
        }
    }

    /// Build an interface from the descriptions of a passthrough module's entry points.
    ///
    /// Entry points without a description are left out. Return the name of the
    /// entry point whose description is invalid along with the error.
    pub fn from_passthrough(
        entry_points: &[wgt::PassthroughShaderEntryPoint],
        limits: wgt::Limits,
    ) -> Result<Option<Self>, (String, PassthroughInterfaceError)> {
        let described = entry_points
            .iter()
            .filter(|entry_point| entry_point.interface.is_some())
            .count();
        if described != 0 && described != entry_points.len() {
            let undescribed = entry_points
                .iter()
                .find(|entry_point| entry_point.interface.is_none())
                .unwrap();
            return Err((
                undescribed.name.to_string(),
                PassthroughInterfaceError::Undescribed,
            ));
        }

        let mut resources = naga::Arena::new();
        let mut interface_entry_points = FastHashMap::default();
        for entry_point in entry_points {
            let Some(ref description) = entry_point.interface else {
                continue;
            };
            let ep =
                Self::passthrough_entry_point(entry_point, description, &mut resources, &limits)
                    .map_err(|error| (entry_point.name.to_string(), error))?;
            let key = EntryPointKey(description.stage, entry_point.name.to_string());
            if interface_entry_points.insert(key, ep).is_some() {
                return Err((
                    entry_point.name.to_string(),
                    PassthroughInterfaceError::DuplicateEntryPoint,
                ));
            }
        }
        if interface_entry_points.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self {
            limits,
            resources,
            entry_points: interface_entry_points,
        }))
    }

    fn passthrough_entry_point(
        entry_point: &wgt::PassthroughShaderEntryPoint,
        description: &wgt::PassthroughEntryPointInterfaceInfo,
        resources: &mut naga::Arena<Resource>,
        limits: &wgt::Limits,
    ) -> Result<EntryPoint, PassthroughInterfaceError> {
        const LOAD_STORE: naga::StorageAccess =
            naga::StorageAccess::LOAD.union(naga::StorageAccess::STORE);

        let mut ep = EntryPoint::default();
        for &wgt::PassthroughBinding { binding: bind, ty } in description.bindings.iter() {
            let texture = |view_dimension, class| {
                let (dim, arrayed) = match view_dimension {
                    wgt::TextureViewDimension::D1 => (naga::ImageDimension::D1, false),
                    wgt::TextureViewDimension::D2 => (naga::ImageDimension::D2, false),
                    wgt::TextureViewDimension::D2Array => (naga::ImageDimension::D2, true),
                    wgt::TextureViewDimension::Cube => (naga::ImageDimension::Cube, false),
                    wgt::TextureViewDimension::CubeArray => (naga::ImageDimension::Cube, true),
                    wgt::TextureViewDimension::D3 => (naga::ImageDimension::D3, false),
                };
                ResourceType::Texture {
                    dim,
                    arrayed,
                    class,
                }
            };
            let (ty, class) = match ty {
                BindingType::Buffer {
                    ty,
                    has_dynamic_offset: _,
                    min_binding_size,
                } => {
                    let minimum_binding_size = min_binding_size
                        .ok_or(PassthroughInterfaceError::MissingMinBindingSize(bind))?;
                    let class = match ty {
                        wgt::BufferBindingType::Uniform => naga::AddressSpace::Uniform,
                        wgt::BufferBindingType::Storage { read_only: true } => {
                            naga::AddressSpace::Storage {
                                access: naga::StorageAccess::LOAD,
                            }
                        }
                        wgt::BufferBindingType::Storage { read_only: false } => {
                            naga::AddressSpace::Storage { access: LOAD_STORE }
                        }
                    };
                    (
                        ResourceType::Buffer {
                            minimum_binding_size,
                        },
                        class,
                    )
                }
                BindingType::Sampler(ty) => (
                    ResourceType::Sampler {
                        comparison: ty == wgt::SamplerBindingType::Comparison,
                    },
                    naga::AddressSpace::Handle,
                ),
                BindingType::Texture {
                    sample_type,
                    view_dimension,
                    multisampled: multi,
                } => {
                    let class = match sample_type {
                        wgt::TextureSampleType::Float { .. } => naga::ImageClass::Sampled {
                            kind: naga::ScalarKind::Float,
                            multi,
                        },
                        wgt::TextureSampleType::Sint => naga::ImageClass::Sampled {
                            kind: naga::ScalarKind::Sint,
                            multi,
                        },
                        wgt::TextureSampleType::Uint => naga::ImageClass::Sampled {
                            kind: naga::ScalarKind::Uint,
                            multi,
                        },
                        wgt::TextureSampleType::Depth => naga::ImageClass::Depth { multi },
                    };
                    (texture(view_dimension, class), naga::AddressSpace::Handle)
                }
                BindingType::StorageTexture {
                    access,
                    format,
                    view_dimension,
                } => {
                    let format = map_storage_format_to_naga(format).ok_or(
                        PassthroughInterfaceError::BadStorageFormat {
                            binding: bind,
                            format,
                        },
                    )?;
                    let access = match access {
                        wgt::StorageTextureAccess::ReadOnly => naga::StorageAccess::LOAD,
                        wgt::StorageTextureAccess::WriteOnly => naga::StorageAccess::STORE,
                        wgt::StorageTextureAccess::ReadWrite => LOAD_STORE,
                        wgt::StorageTextureAccess::Atomic => {
                            naga::StorageAccess::ATOMIC | LOAD_STORE
                        }
                    };
                    (
                        texture(view_dimension, naga::ImageClass::Storage { format, access }),
                        naga::AddressSpace::Handle,
                    )
                }
                BindingType::ExternalTexture => {
                    return Err(PassthroughInterfaceError::ExternalTexture(bind));
                }
                BindingType::AccelerationStructure { vertex_return } => (
                    ResourceType::AccelerationStructure { vertex_return },
                    naga::AddressSpace::Handle,
                ),
            };
            ep.resources.push(resources.append(
                Resource {
                    name: None,
                    bind,
                    ty,
                    class,
                },
                Default::default(),
            ));
        }

        for &(texture, sampler) in entry_point.texture_sampler_pairs.iter() {
            let find = |bind| {
                ep.resources
                    .iter()
                    .copied()
                    .find(|&handle| resources[handle].bind == bind)
            };
            let pair = find(texture).zip(find(sampler)).filter(|&(t, s)| {
                matches!(
                    resources[t].ty,
                    ResourceType::Texture {
                        class: naga::ImageClass::Sampled { .. }
                            | naga::ImageClass::Depth { .. }
                            | naga::ImageClass::External,
                        ..
                    }
                ) && matches!(resources[s].ty, ResourceType::Sampler { .. })
            });
            let Some(pair) = pair else {
                return Err(PassthroughInterfaceError::InvalidSamplingPair { texture, sampler });
            };
            ep.sampling_pairs.insert(pair);
        }

        let (x, y, z) = entry_point.workgroup_size;
        ep.workgroup_size = [x, y, z];
        ep.workgroup_storage_size = u64::from(description.total_workgroup_memory);

        let size = description.immediate_data_size;
        if size > limits.max_immediate_size {
            return Err(PassthroughInterfaceError::ImmediateDataTooLarge {
                size,
                limit: limits.max_immediate_size,
            });
        }
        let mut slots = naga::valid::ImmediateSlots::default();
        for range in description.immediate_data_ranges.iter() {
            if range.is_empty() || range.end > size {
                return Err(PassthroughInterfaceError::InvalidImmediateDataRange {
                    range: range.clone(),
                    size,
                });
            }
            // Like WGSL's AccessibleSlots: every 4-byte slot the range touches.
            if let Ok(range_slots) =
                naga::valid::ImmediateSlots::from_range(range.start, range.end - range.start)
            {
                slots |= range_slots;
            }
        }
        // As on the Naga path, more than 256 bytes can't be tracked and fails at layout creation.
        ep.immediate_usage = if size > 256 {
            naga::valid::ImmediateUsage::Invalid { size }
        } else {
            naga::valid::ImmediateUsage::Valid { slots, size }
        };

        match description.stage {
            naga::ShaderStage::Vertex
            | naga::ShaderStage::Fragment
            | naga::ShaderStage::Compute => {}
            stage => return Err(PassthroughInterfaceError::UnsupportedStage(stage)),
        }
        let clip_distance_count = entry_point.clip_distance_count;
        let varyings =
            |list, output| Self::passthrough_varyings(entry_point, description.stage, list, output);
        ep.inputs = varyings(&description.inputs, false)?;
        ep.outputs = varyings(&description.outputs, true)?;
        let writes_clip_distances = ep
            .outputs
            .iter()
            .any(|output| matches!(*output, Varying::BuiltIn(BuiltIn::ClipDistances { .. })));
        if !writes_clip_distances && clip_distance_count != 0 {
            return Err(PassthroughInterfaceError::InvalidClipDistanceCount(
                clip_distance_count,
            ));
        }
        let user_defined = |varyings: &[wgt::PassthroughVarying]| {
            varyings
                .iter()
                .filter_map(|varying| match *varying {
                    wgt::PassthroughVarying::UserDefined {
                        location,
                        ty,
                        blend_src,
                        ..
                    } => Some((location, blend_src, ty)),
                    wgt::PassthroughVarying::BuiltIn(_) => None,
                })
                .collect::<Vec<_>>()
        };
        let outputs = user_defined(&description.outputs);
        ep.dual_source_blending = outputs.iter().any(|&(_, blend_src, _)| blend_src.is_some());
        let blend_src_input = user_defined(&description.inputs)
            .iter()
            .any(|&(_, blend_src, _)| blend_src.is_some());
        // As in WGSL, blend sources are two fragment outputs of the same type at location 0.
        if blend_src_input
            || ep.dual_source_blending
                && !matches!(
                    (description.stage, outputs.as_slice()),
                    (naga::ShaderStage::Fragment, &[(0, Some(a), ty_a), (0, Some(b), ty_b)])
                        if matches!((a, b), (0, 1) | (1, 0)) && ty_a == ty_b
                )
        {
            return Err(PassthroughInterfaceError::InvalidBlendSources);
        }
        Ok(ep)
    }

    /// Convert the inputs, or the outputs if `output`, of a passthrough entry point, checking
    /// them as Naga checks a module's varyings.
    fn passthrough_varyings(
        entry_point: &wgt::PassthroughShaderEntryPoint,
        stage: naga::ShaderStage,
        varyings: &[wgt::PassthroughVarying],
        output: bool,
    ) -> Result<Vec<Varying>, PassthroughInterfaceError> {
        use naga::{Interpolation as I, Sampling as S};
        let fragment_input = stage == naga::ShaderStage::Fragment && !output;
        let needs_interpolation = match stage {
            naga::ShaderStage::Vertex => output,
            naga::ShaderStage::Fragment => !output,
            _ => false,
        };
        let mut locations = FastHashSet::default();
        let mut built_ins = FastHashSet::default();
        let mut list = Vec::with_capacity(varyings.len());
        for &varying in varyings {
            list.push(match varying {
                wgt::PassthroughVarying::UserDefined {
                    location,
                    ty,
                    interpolation,
                    sampling,
                    per_primitive,
                    blend_src,
                } => {
                    if !locations.insert((location, blend_src)) {
                        return Err(PassthroughInterfaceError::DuplicateLocation { location });
                    }
                    if per_primitive && !fragment_input {
                        return Err(PassthroughInterfaceError::InvalidPerPrimitive { location });
                    }
                    let integer = matches!(
                        ty.scalar,
                        wgt::PassthroughScalarType::I32 | wgt::PassthroughScalarType::U32
                    );
                    let valid_interpolation = if interpolation == Some(I::PerVertex) {
                        fragment_input && sampling.is_none()
                    } else {
                        let valid_pair = match (interpolation, sampling) {
                            (None, _) | (_, None) => true,
                            (Some(I::Perspective | I::Linear), Some(sampling)) => {
                                matches!(sampling, S::Center | S::Centroid | S::Sample)
                            }
                            (Some(I::Flat), Some(sampling)) => {
                                matches!(sampling, S::First | S::Either)
                            }
                            (Some(I::PerVertex), _) => unreachable!(),
                        };
                        let interpolated = needs_interpolation && !per_primitive;
                        valid_pair
                            && match interpolation {
                                _ if !interpolated => true,
                                Some(interpolation) if integer => interpolation == I::Flat,
                                interpolation => interpolation.is_some(),
                            }
                    };
                    if !valid_interpolation {
                        return Err(PassthroughInterfaceError::InvalidInterpolation { location });
                    }
                    let scalar = match ty.scalar {
                        wgt::PassthroughScalarType::F16 => naga::Scalar::F16,
                        wgt::PassthroughScalarType::F32 => naga::Scalar::F32,
                        wgt::PassthroughScalarType::F64 => naga::Scalar::F64,
                        wgt::PassthroughScalarType::I32 => naga::Scalar::I32,
                        wgt::PassthroughScalarType::U32 => naga::Scalar::U32,
                    };
                    let dim = match ty.components {
                        1 => NumericDimension::Scalar,
                        2 => NumericDimension::Vector(naga::VectorSize::Bi),
                        3 => NumericDimension::Vector(naga::VectorSize::Tri),
                        4 => NumericDimension::Vector(naga::VectorSize::Quad),
                        components => {
                            return Err(PassthroughInterfaceError::InvalidVaryingComponents {
                                location,
                                components,
                            })
                        }
                    };
                    Varying::UserDefined {
                        location,
                        iv: InterfaceVar {
                            ty: NumericType { dim, scalar },
                            interpolation,
                            sampling,
                            per_primitive,
                        },
                    }
                }
                wgt::PassthroughVarying::BuiltIn(built_in) => {
                    // Like Naga, ignore the fields of a built-in when looking for duplicates.
                    let canonical = match built_in {
                        naga::BuiltIn::Position { .. } => {
                            naga::BuiltIn::Position { invariant: false }
                        }
                        naga::BuiltIn::Barycentric { .. } => {
                            naga::BuiltIn::Barycentric { perspective: false }
                        }
                        other => other,
                    };
                    if !built_ins.insert(canonical) {
                        return Err(PassthroughInterfaceError::DuplicateBuiltIn(built_in));
                    }
                    if !passthrough_built_in_allowed(stage, output, built_in) {
                        return Err(PassthroughInterfaceError::InvalidBuiltIn {
                            built_in,
                            stage,
                            output,
                        });
                    }
                    let (_, y, z) = entry_point.workgroup_size;
                    if matches!(
                        built_in,
                        naga::BuiltIn::SubgroupId | naga::BuiltIn::SubgroupInvocationId
                    ) && (y > 1 || z > 1)
                    {
                        return Err(PassthroughInterfaceError::MultiDimensionalSubgroupBuiltIn(
                            built_in,
                        ));
                    }
                    Varying::BuiltIn(match built_in {
                        naga::BuiltIn::ClipDistances => {
                            let array_size = entry_point.clip_distance_count;
                            if !(1..=8).contains(&array_size) {
                                return Err(PassthroughInterfaceError::InvalidClipDistanceCount(
                                    array_size,
                                ));
                            }
                            BuiltIn::ClipDistances { array_size }
                        }
                        built_in => BuiltIn::from_naga(built_in),
                    })
                }
            });
        }
        Ok(list)
    }

    pub(crate) fn has_entry_point_named(&self, name: &str) -> bool {
        self.entry_points.keys().any(|key| key.1 == name)
    }

    pub(crate) fn has_entry_point(&self, stage: naga::ShaderStage, name: &str) -> bool {
        self.entry_points
            .contains_key(&EntryPointKeyRef(stage, name))
    }

    fn immediate_usage(
        &self,
        stage: naga::ShaderStage,
        entry_point_name: &str,
    ) -> naga::valid::ImmediateUsage {
        self.entry_points
            .get(&EntryPointKeyRef(stage, entry_point_name))
            .map(|ep| ep.immediate_usage)
            .unwrap_or_default()
    }

    /// Analyze and validate an entry point for use as a given shader stage.
    ///
    /// Validate the entry point named `entry_point_name` for use in
    /// `shader_stage`:
    ///
    /// - Apply the WebGPU specification's [validating inter-stage interfaces]
    ///   algorithm.
    ///
    /// - Enforce workgroup size limits.
    ///
    /// - Check bind group layouts, and fill in derived bind group layouts.
    ///
    /// - Compute the minimum binding sizes, given the shader's resource
    ///   interface.
    ///
    /// - Check the compatibility between textures and samplers.
    ///
    /// Given `inputs`, describing this stage's inputs, return a [`StageIo`]
    /// describing its outputs.
    ///
    /// [validating inter-stage interfaces]: https://www.w3.org/TR/webgpu/#abstract-opdef-validating-inter-stage-interfaces
    pub fn check_stage(
        &self,
        resources: &mut PipelineResources,
        entry_point_name: &str,
        shader_stage: ShaderStageForValidation,
        inputs: StageIo,
        primitive_topology: Option<wgt::PrimitiveTopology>,
    ) -> Result<StageIo, StageError> {
        // Since a shader module can have multiple entry points with the same name,
        // we need to look for one with the right execution model.
        let pair = EntryPointKeyRef(shader_stage.to_naga(), entry_point_name);
        let entry_point = match self.entry_points.get(&pair) {
            Some(some) => some,
            None => {
                return Err(StageError::NoEntryPointWithNameForStage {
                    name: pair.1.to_string(),
                    stage: shader_stage.to_naga(),
                })
            }
        };
        let EntryPointKeyRef(_, entry_point_name) = pair;

        let stage_bit = shader_stage.to_wgt_bit();
        let PipelineResources {
            ref mut layout,
            ref mut minimum_binding_sizes,
            ref mut immediates,
        } = *resources;

        // check resources visibility
        for &handle in entry_point.resources.iter() {
            let res = &self.resources[handle];
            let result = 'err: {
                match layout {
                    BindingLayoutSource::Provided(pipeline_layout) => {
                        // update the required binding size for this buffer
                        if let ResourceType::Buffer {
                            minimum_binding_size,
                        } = res.ty
                        {
                            match minimum_binding_sizes.entry(res.bind) {
                                Entry::Occupied(e) => {
                                    *e.into_mut() = minimum_binding_size.max(*e.get());
                                }
                                Entry::Vacant(e) => {
                                    e.insert(minimum_binding_size);
                                }
                            }
                        }

                        let Some(entry) =
                            pipeline_layout.get_bgl_entry(res.bind.group, res.bind.binding)
                        else {
                            break 'err Err(BindingError::Missing);
                        };

                        if !entry.visibility.contains(stage_bit) {
                            break 'err Err(BindingError::Invisible);
                        }

                        res.check_binding_use(entry)
                    }
                    BindingLayoutSource::Derived(layouts) => {
                        let Some(map) = layouts.get_mut(res.bind.group as usize) else {
                            break 'err Err(BindingError::Missing);
                        };

                        let ty = match res.derive_binding_type(
                            entry_point
                                .sampling_pairs
                                .iter()
                                .any(|&(im, _samp)| im == handle),
                        ) {
                            Ok(ty) => ty,
                            Err(error) => break 'err Err(error),
                        };

                        match map.entry(res.bind.binding) {
                            indexmap::map::Entry::Occupied(e) if e.get().ty != ty => {
                                break 'err Err(BindingError::InconsistentlyDerivedType)
                            }
                            indexmap::map::Entry::Occupied(e) => {
                                e.into_mut().visibility |= stage_bit;
                            }
                            indexmap::map::Entry::Vacant(e) => {
                                e.insert(BindGroupLayoutEntry {
                                    binding: res.bind.binding,
                                    ty,
                                    visibility: stage_bit,
                                    count: None,
                                });
                            }
                        }
                        Ok(())
                    }
                }
            };
            if let Err(error) = result {
                return Err(StageError::Binding(res.bind, error));
            }
        }

        // Check the compatibility between textures and samplers
        //
        // We only need to do this if the binding layout is provided by the user, as derived
        // layouts will inherently be correctly tagged.
        if let BindingLayoutSource::Provided(pipeline_layout) = layout {
            for &(texture_handle, sampler_handle) in entry_point.sampling_pairs.iter() {
                let texture_bind = &self.resources[texture_handle].bind;
                let sampler_bind = &self.resources[sampler_handle].bind;
                let texture_layout = pipeline_layout
                    .get_bgl_entry(texture_bind.group, texture_bind.binding)
                    .unwrap();
                let sampler_layout = pipeline_layout
                    .get_bgl_entry(sampler_bind.group, sampler_bind.binding)
                    .unwrap();
                assert!(texture_layout.visibility.contains(stage_bit));
                assert!(sampler_layout.visibility.contains(stage_bit));

                let sampler_filtering = matches!(
                    sampler_layout.ty,
                    BindingType::Sampler(wgt::SamplerBindingType::Filtering)
                );
                let texture_sample_type = match texture_layout.ty {
                    BindingType::Texture { sample_type, .. } => sample_type,
                    BindingType::ExternalTexture => {
                        wgt::TextureSampleType::Float { filterable: true }
                    }
                    _ => unreachable!(),
                };

                let error = match (sampler_filtering, texture_sample_type) {
                    (true, wgt::TextureSampleType::Float { filterable: false }) => {
                        Some(FilteringError::Float)
                    }
                    (true, wgt::TextureSampleType::Sint) => Some(FilteringError::Integer),
                    (true, wgt::TextureSampleType::Uint) => Some(FilteringError::Integer),
                    _ => None,
                };

                if let Some(error) = error {
                    return Err(StageError::Filtering {
                        texture: *texture_bind,
                        sampler: *sampler_bind,
                        error,
                    });
                }
            }
        }

        // check workgroup size limits
        if shader_stage.to_naga().compute_like() {
            let workgroup_size_check = match shader_stage.to_naga() {
                naga::ShaderStage::Compute => WorkgroupSizeCheck {
                    dimensions: &entry_point.workgroup_size,
                    per_dimension_limits: &[
                        self.limits.max_compute_workgroup_size_x,
                        self.limits.max_compute_workgroup_size_y,
                        self.limits.max_compute_workgroup_size_z,
                    ],
                    per_dimension_limits_desc: "max_compute_workgroup_size_*",

                    total_limit: self.limits.max_compute_invocations_per_workgroup,
                    total_limit_desc: "max_compute_invocations_per_workgroup",
                },
                naga::ShaderStage::Task => WorkgroupSizeCheck {
                    dimensions: &entry_point.workgroup_size,
                    per_dimension_limits: &[self.limits.max_task_invocations_per_dimension; 3],
                    per_dimension_limits_desc: "max_task_invocations_per_dimension",

                    total_limit: self.limits.max_task_invocations_per_workgroup,
                    total_limit_desc: "max_task_invocations_per_workgroup",
                },
                naga::ShaderStage::Mesh => WorkgroupSizeCheck {
                    dimensions: &entry_point.workgroup_size,
                    per_dimension_limits: &[self.limits.max_mesh_invocations_per_dimension; 3],
                    per_dimension_limits_desc: "max_mesh_invocations_per_dimension",

                    total_limit: self.limits.max_mesh_invocations_per_workgroup,
                    total_limit_desc: "max_mesh_invocations_per_workgroup",
                },
                _ => unreachable!(),
            };

            if entry_point.workgroup_storage_size
                > u64::from(self.limits.max_compute_workgroup_storage_size)
            {
                return Err(StageError::WorkgroupStorageSizeLimitExceeded {
                    used: entry_point.workgroup_storage_size,
                    limit: self.limits.max_compute_workgroup_storage_size,
                    limit_desc: "max_compute_workgroup_storage_size",
                });
            }

            let total = workgroup_size_check.check_and_compute_total_invocations()?;
            if total == 0 {
                return Err(StageError::InvalidWorkgroupSize(
                    InvalidWorkgroupSizeError::Zero {
                        dimensions: entry_point.workgroup_size,
                    },
                ));
            }
        }

        let mut this_stage_primitive_index = false;
        let mut has_draw_id = false;
        let mut has_per_vertex = false;

        // check inputs compatibility
        for input in entry_point.inputs.iter() {
            match *input {
                Varying::UserDefined { location, ref iv } => {
                    let result = inputs
                        .varyings
                        .get(&location)
                        .ok_or(InputError::Missing)
                        .and_then(|provided| {
                            let (compatible, per_primitive_correct) = match shader_stage.to_naga() {
                                // For vertex attributes, there are defaults filled out
                                // by the driver if data is not provided.
                                naga::ShaderStage::Vertex => {
                                    let is_compatible =
                                        iv.ty.scalar.kind == provided.ty.scalar.kind;
                                    // vertex inputs don't count towards inter-stage
                                    (is_compatible, !iv.per_primitive)
                                }
                                naga::ShaderStage::Fragment => {
                                    if iv.interpolation != provided.interpolation {
                                        return Err(InputError::InterpolationMismatch(
                                            provided.interpolation,
                                        ));
                                    }
                                    if iv.sampling != provided.sampling {
                                        return Err(InputError::SamplingMismatch(
                                            provided.sampling,
                                        ));
                                    }
                                    (
                                        iv.ty == provided.ty,
                                        iv.per_primitive == provided.per_primitive,
                                    )
                                }
                                // These can't have varying inputs
                                naga::ShaderStage::Compute
                                | naga::ShaderStage::Task
                                | naga::ShaderStage::Mesh => (false, false),
                                naga::ShaderStage::RayGeneration
                                | naga::ShaderStage::AnyHit
                                | naga::ShaderStage::ClosestHit
                                | naga::ShaderStage::Miss => {
                                    unreachable!()
                                }
                            };
                            if !compatible {
                                return Err(InputError::WrongType(provided.ty));
                            } else if !per_primitive_correct {
                                return Err(InputError::WrongPerPrimitive {
                                    pipeline_input: provided.per_primitive,
                                    shader: iv.per_primitive,
                                });
                            }
                            Ok(())
                        });

                    if let Err(error) = result {
                        return Err(StageError::Input {
                            location,
                            var: iv.clone(),
                            error,
                        });
                    }
                    has_per_vertex |= iv.interpolation == Some(naga::Interpolation::PerVertex);
                }
                Varying::BuiltIn(BuiltIn::PrimitiveIndex) => {
                    this_stage_primitive_index = true;
                }
                Varying::BuiltIn(BuiltIn::DrawIndex) => {
                    has_draw_id = true;
                }
                Varying::BuiltIn(_) => {}
            }
        }

        match shader_stage {
            ShaderStageForValidation::Vertex {
                topology,
                compare_function,
            } => {
                let mut max_vertex_shader_output_variables =
                    self.limits.max_inter_stage_shader_variables;
                let mut max_vertex_shader_output_location = max_vertex_shader_output_variables - 1;

                let point_list_deduction = if topology == wgt::PrimitiveTopology::PointList {
                    Some(MaxVertexShaderOutputDeduction::PointListPrimitiveTopology)
                } else {
                    None
                };

                let clip_distance_deductions = entry_point.outputs.iter().filter_map(|output| {
                    if let &Varying::BuiltIn(BuiltIn::ClipDistances { array_size }) = output {
                        Some(MaxVertexShaderOutputDeduction::ClipDistances { array_size })
                    } else {
                        None
                    }
                });
                debug_assert!(
                    clip_distance_deductions.clone().count() <= 1,
                    "multiple `clip_distances` outputs found"
                );

                let deductions = point_list_deduction
                    .into_iter()
                    .chain(clip_distance_deductions);

                for deduction in deductions.clone() {
                    // NOTE: Deductions, in the current version of the spec. we implement, do not
                    // ever exceed the minimum variables available.
                    max_vertex_shader_output_variables = max_vertex_shader_output_variables
                        .checked_sub(deduction.for_variables())
                        .unwrap();
                    max_vertex_shader_output_location = max_vertex_shader_output_location
                        .checked_sub(deduction.for_location())
                        .unwrap();
                }

                let mut num_user_defined_outputs = 0;

                for output in entry_point.outputs.iter() {
                    match *output {
                        Varying::UserDefined { ref iv, location } => {
                            if location > max_vertex_shader_output_location {
                                return Err(StageError::VertexOutputLocationTooLarge {
                                    location,
                                    var: iv.clone(),
                                    limit: self.limits.max_inter_stage_shader_variables,
                                    deductions: deductions.collect(),
                                });
                            }
                            num_user_defined_outputs += 1;
                        }
                        Varying::BuiltIn(_) => {}
                    };

                    if let Some(
                        cmp @ wgt::CompareFunction::Equal | cmp @ wgt::CompareFunction::NotEqual,
                    ) = compare_function
                    {
                        if let Varying::BuiltIn(BuiltIn::Position { invariant: false }) = *output {
                            log::warn!(
                                concat!(
                                    "Vertex shader with entry point {} outputs a ",
                                    "@builtin(position) without the @invariant attribute and ",
                                    "is used in a pipeline with {cmp:?}. On some machines, ",
                                    "this can cause bad artifacting as {cmp:?} assumes the ",
                                    "values output from the vertex shader exactly match the ",
                                    "value in the depth buffer. The @invariant attribute on the ",
                                    "@builtin(position) vertex output ensures that the exact ",
                                    "same pixel depths are used every render."
                                ),
                                entry_point_name,
                                cmp = cmp
                            );
                        }
                    }
                }

                if num_user_defined_outputs > max_vertex_shader_output_variables {
                    return Err(StageError::TooManyUserDefinedVertexOutputs {
                        num_found: num_user_defined_outputs,
                        limit: self.limits.max_inter_stage_shader_variables,
                        deductions: deductions.collect(),
                    });
                }
            }
            ShaderStageForValidation::Fragment {
                dual_source_blending,
                has_depth_attachment,
            } => {
                let mut max_fragment_shader_input_variables =
                    self.limits.max_inter_stage_shader_variables;

                let deductions = entry_point.inputs.iter().filter_map(|output| match output {
                    Varying::UserDefined { .. } => None,
                    Varying::BuiltIn(builtin) => {
                        MaxFragmentShaderInputDeduction::from_inter_stage_builtin(builtin.to_naga())
                            .or_else(|| {
                                unreachable!(
                                    concat!(
                                        "unexpected built-in provided; ",
                                        "{:?} is not used for fragment stage input",
                                    ),
                                    builtin
                                )
                            })
                    }
                });

                for deduction in deductions.clone() {
                    // NOTE: Deductions, in the current version of the spec. we implement, do not
                    // ever exceed the minimum variables available.
                    max_fragment_shader_input_variables = max_fragment_shader_input_variables
                        .checked_sub(deduction.for_variables())
                        .unwrap();
                }

                let mut num_user_defined_inputs = 0;

                for output in entry_point.inputs.iter() {
                    match *output {
                        Varying::UserDefined { ref iv, location } => {
                            if location >= self.limits.max_inter_stage_shader_variables {
                                return Err(StageError::FragmentInputLocationTooLarge {
                                    location,
                                    var: iv.clone(),
                                    limit: self.limits.max_inter_stage_shader_variables,
                                    deductions: deductions.collect(),
                                });
                            }
                            num_user_defined_inputs += 1;
                        }
                        Varying::BuiltIn(_) => {}
                    };
                }

                if num_user_defined_inputs > max_fragment_shader_input_variables {
                    return Err(StageError::TooManyUserDefinedFragmentInputs {
                        num_found: num_user_defined_inputs,
                        limit: self.limits.max_inter_stage_shader_variables,
                        deductions: deductions.collect(),
                    });
                }

                for output in &entry_point.outputs {
                    let &Varying::UserDefined { location, ref iv } = output else {
                        continue;
                    };
                    if location >= self.limits.max_color_attachments {
                        return Err(StageError::ColorAttachmentLocationTooLarge {
                            location,
                            var: iv.clone(),
                            limit: self.limits.max_color_attachments,
                        });
                    }
                }

                // If the pipeline uses dual-source blending, then the shader
                // must configure appropriate I/O, but it is not an error to
                // use a shader that defines the I/O in a pipeline that only
                // uses one blend source.
                if dual_source_blending && !entry_point.dual_source_blending {
                    return Err(StageError::InvalidDualSourceBlending);
                }

                if entry_point
                    .outputs
                    .contains(&Varying::BuiltIn(BuiltIn::FragDepth))
                    && !has_depth_attachment
                {
                    return Err(StageError::MissingFragDepthAttachment);
                }
            }
            ShaderStageForValidation::Mesh => {
                for output in &entry_point.outputs {
                    if matches!(output, Varying::BuiltIn(BuiltIn::PrimitiveIndex)) {
                        this_stage_primitive_index = true;
                    }
                }
            }
            _ => (),
        }

        if let Some(ref mesh_info) = entry_point.mesh_info {
            if mesh_info.max_vertices > self.limits.max_mesh_output_vertices {
                return Err(StageError::TooManyMeshVertices {
                    limit: self.limits.max_mesh_output_vertices,
                    value: mesh_info.max_vertices,
                });
            }
            if mesh_info.max_primitives > self.limits.max_mesh_output_primitives {
                return Err(StageError::TooManyMeshPrimitives {
                    limit: self.limits.max_mesh_output_primitives,
                    value: mesh_info.max_primitives,
                });
            }
            if primitive_topology != Some(mesh_info.primitive_topology) {
                return Err(StageError::MeshTopologyMismatch);
            }
        }
        if let Some(task_payload_size) = entry_point.task_payload_size {
            if task_payload_size > self.limits.max_task_payload_size {
                return Err(StageError::TaskPayloadTooLarge {
                    limit: self.limits.max_task_payload_size,
                    value: task_payload_size,
                });
            }
        }
        if shader_stage.to_naga() == naga::ShaderStage::Mesh
            && entry_point.task_payload_size != inputs.task_payload_size
        {
            return Err(StageError::TaskPayloadMustMatch {
                input: inputs.task_payload_size,
                shader: entry_point.task_payload_size,
            });
        }

        // Fragment shader primitive index is treated like a varying
        if shader_stage.to_naga() == naga::ShaderStage::Fragment
            && this_stage_primitive_index
            && inputs.primitive_index == Some(false)
        {
            return Err(StageError::InvalidPrimitiveIndex);
        } else if shader_stage.to_naga() == naga::ShaderStage::Fragment
            && !this_stage_primitive_index
            && inputs.primitive_index == Some(true)
        {
            return Err(StageError::MissingPrimitiveIndex);
        }
        if shader_stage.to_naga() == naga::ShaderStage::Mesh
            && inputs.task_payload_size.is_some()
            && has_draw_id
        {
            return Err(StageError::DrawIdError);
        }

        if primitive_topology.is_none_or(|e| !e.is_triangles()) && has_per_vertex {
            return Err(StageError::PerVertexNotTriangles);
        }

        let outputs = entry_point
            .outputs
            .iter()
            .filter_map(|output| match *output {
                Varying::UserDefined { location, ref iv } => Some((location, iv.clone())),
                Varying::BuiltIn(_) => None,
            })
            .collect();

        let immediate_usage = self
            .immediate_usage(shader_stage.to_naga(), entry_point_name)
            .merge(immediates);

        // Check pipeline layout immediate size
        if let BindingLayoutSource::Provided(pipeline_layout) = layout {
            if pipeline_layout.immediate_size < immediate_usage.size() {
                return Err(StageError::LayoutImmediateSize {
                    layout: pipeline_layout.immediate_size,
                    required: immediate_usage.size(),
                });
            }
        }

        *immediates = immediate_usage;

        let mut ray_tracing_payload = inputs.ray_tracing_payload;

        let current_ray_payload = entry_point.ray_tracing_payload.clone();

        if let (Some(ray_tracing_payload), Some(current_ray_payload)) =
            (ray_tracing_payload.as_ref(), current_ray_payload.as_ref())
        {
            if ray_tracing_payload != current_ray_payload {
                return Err(StageError::RayTracingPayloadMismatch);
            }
        }

        // We've just checked that if there was previously a payload, it is the same as
        // the current payload (if any), so the two must be the same if both `Some`, so
        // this doesn't go over any validation.
        if let Some(current_ray_payload) = current_ray_payload {
            ray_tracing_payload = Some(current_ray_payload)
        }

        Ok(StageIo {
            task_payload_size: entry_point.task_payload_size,
            varyings: outputs,
            primitive_index: if shader_stage.to_naga() == naga::ShaderStage::Mesh {
                Some(this_stage_primitive_index)
            } else {
                None
            },
            ray_tracing_payload,
        })
    }
}

/// Whether Naga allows `built_in` as an input, or an output if `output`, of a `stage` entry point.
fn passthrough_built_in_allowed(
    stage: naga::ShaderStage,
    output: bool,
    built_in: naga::BuiltIn,
) -> bool {
    use naga::{BuiltIn as Bi, ShaderStage as St};
    match (stage, output) {
        (St::Vertex, false) => matches!(
            built_in,
            Bi::VertexIndex
                | Bi::InstanceIndex
                | Bi::BaseVertex
                | Bi::BaseInstance
                | Bi::DrawIndex
                | Bi::ViewIndex
        ),
        (St::Vertex, true) => {
            matches!(
                built_in,
                Bi::Position { .. } | Bi::ClipDistances | Bi::PointSize
            )
        }
        (St::Fragment, false) => {
            MaxFragmentShaderInputDeduction::from_inter_stage_builtin(built_in).is_some()
        }
        (St::Fragment, true) => matches!(built_in, Bi::FragDepth | Bi::SampleMask),
        (St::Compute, false) => matches!(
            built_in,
            Bi::GlobalInvocationId
                | Bi::LocalInvocationId
                | Bi::LocalInvocationIndex
                | Bi::WorkGroupId
                | Bi::WorkGroupSize
                | Bi::NumWorkGroups
                | Bi::NumSubgroups
                | Bi::SubgroupId
                | Bi::SubgroupSize
                | Bi::SubgroupInvocationId
        ),
        _ => false,
    }
}

/// Validate what Metal and GL need to run a passthrough entry point, so that the values cannot
/// make wgpu-hal panic or exceed device limits.
pub(crate) fn validate_passthrough_backend_info(
    entry_point: &wgt::PassthroughShaderEntryPoint,
    limits: &wgt::Limits,
    has_metal_code: bool,
) -> Result<(), PassthroughInterfaceError> {
    if let Some(ref interface) = entry_point.interface {
        let reads_attributes = interface.stage == wgt::ShaderStage::Vertex
            && interface
                .inputs
                .iter()
                .any(|input| matches!(input, wgt::PassthroughVarying::UserDefined { .. }));
        if has_metal_code && reads_attributes && entry_point.metal.vertex_buffers.is_empty() {
            return Err(PassthroughInterfaceError::MissingMetalVertexBuffers);
        }
    }

    if entry_point.clip_distance_count > 8 {
        return Err(PassthroughInterfaceError::InvalidClipDistanceCount(
            entry_point.clip_distance_count,
        ));
    }

    let sized_buffers = entry_point.metal.sized_buffers.len();
    if sized_buffers > limits.max_storage_buffers_per_shader_stage as usize {
        return Err(PassthroughInterfaceError::TooManySizedBuffers {
            count: sized_buffers,
            max: limits.max_storage_buffers_per_shader_stage,
        });
    }

    // The size of Metal's threadgroup memory argument table.
    const MAX_THREADGROUP_MEMORY_ARGUMENTS: usize = 31;
    let lengths = &entry_point.metal.threadgroup_memory_lengths;
    if lengths.len() > MAX_THREADGROUP_MEMORY_ARGUMENTS {
        return Err(
            PassthroughInterfaceError::TooManyThreadgroupMemoryArguments {
                count: lengths.len(),
                max: MAX_THREADGROUP_MEMORY_ARGUMENTS,
            },
        );
    }
    let threadgroup_memory = entry_point
        .metal
        .threadgroup_memory_lengths
        .iter()
        .map(|&length| u64::from(length).next_multiple_of(16))
        .sum::<u64>();
    if threadgroup_memory > u64::from(limits.max_compute_workgroup_storage_size) {
        return Err(PassthroughInterfaceError::ThreadgroupMemoryTooLarge {
            size: threadgroup_memory,
            limit: limits.max_compute_workgroup_storage_size,
        });
    }

    let names = entry_point
        .gl
        .resource_names
        .iter()
        .map(|(name, _)| name)
        .chain(
            entry_point
                .gl
                .immediates
                .iter()
                .map(|immediate| &immediate.name),
        );
    for name in names {
        if name.contains('\0') {
            return Err(PassthroughInterfaceError::InvalidGlName(name.clone()));
        }
    }

    let max_immediates = limits.max_immediate_size / 4;
    if entry_point.gl.immediates.len() > max_immediates as usize {
        return Err(PassthroughInterfaceError::TooManyGlImmediates {
            count: entry_point.gl.immediates.len(),
            max: max_immediates,
        });
    }
    for immediate in entry_point.gl.immediates.iter() {
        use wgt::{GlslScalar, GlslUniformType as Ty};
        let supported = match immediate.ty {
            Ty::Scalar(scalar) | Ty::Vector { scalar, .. } => {
                [GlslScalar::F32, GlslScalar::I32, GlslScalar::U32].contains(&scalar)
            }
            Ty::Matrix { scalar, .. } => scalar == GlslScalar::F32,
        };
        if !supported {
            return Err(PassthroughInterfaceError::UnsupportedGlImmediateType {
                name: immediate.name.to_string(),
                ty: immediate.ty,
            });
        }
        let end = u64::from(immediate.offset) + u64::from(immediate.ty.size());
        if immediate.offset % 4 != 0 || end > u64::from(limits.max_immediate_size) {
            return Err(PassthroughInterfaceError::InvalidGlImmediateOffset {
                name: immediate.name.to_string(),
                offset: immediate.offset,
                limit: limits.max_immediate_size,
            });
        }
    }

    Ok(())
}

/// Check that no resource of a passthrough entry point's description is a binding array in the
/// module's `layout`, since descriptions cannot express binding arrays.
pub(crate) fn check_passthrough_bindings_in_layout(
    description: &wgt::PassthroughEntryPointInterfaceInfo,
    layout: &wgt::PassthroughPipelineLayout,
) -> Result<(), PassthroughInterfaceError> {
    for binding in description.bindings.iter().map(|binding| binding.binding) {
        let is_array = layout
            .bind_group_layouts
            .get(binding.group as usize)
            .and_then(|entries| {
                entries
                    .iter()
                    .find(|entry| entry.binding == binding.binding)
            })
            .is_some_and(|entry| entry.count.is_some());
        if is_array {
            return Err(PassthroughInterfaceError::BindingArray(binding));
        }
    }
    Ok(())
}

/// The features and downlevel flags a passthrough entry point's description shows it needs, as
/// WGSL would require them, together with its `used_features`.
pub(crate) fn passthrough_requirements(
    description: &wgt::PassthroughEntryPointInterfaceInfo,
) -> (wgt::Features, wgt::DownlevelFlags) {
    use wgt::{DownlevelFlags as Df, Features as F};

    let mut features = description.used_features;
    let mut downlevel = Df::empty();
    if description.immediate_data_size != 0 {
        features |= F::IMMEDIATES;
    }
    for &varying in description.inputs.iter().chain(description.outputs.iter()) {
        match varying {
            wgt::PassthroughVarying::UserDefined {
                ty,
                interpolation,
                sampling,
                blend_src,
                per_primitive,
                ..
            } => {
                match ty.scalar {
                    wgt::PassthroughScalarType::F16 => features |= F::SHADER_F16,
                    wgt::PassthroughScalarType::F64 => features |= F::SHADER_F64,
                    _ => {}
                }
                match interpolation {
                    Some(naga::Interpolation::PerVertex) => features |= F::SHADER_PER_VERTEX,
                    Some(naga::Interpolation::Linear) => downlevel |= Df::LINEAR_INTERPOLATION,
                    _ => {}
                }
                if sampling == Some(naga::Sampling::Sample) {
                    downlevel |= Df::MULTISAMPLED_SHADING;
                }
                if blend_src.is_some() {
                    features |= F::DUAL_SOURCE_BLENDING;
                }
                if per_primitive {
                    features |= F::EXPERIMENTAL_MESH_SHADER;
                }
            }
            wgt::PassthroughVarying::BuiltIn(built_in) => match built_in {
                naga::BuiltIn::ClipDistances => features |= F::CLIP_DISTANCES,
                naga::BuiltIn::PrimitiveIndex => features |= F::PRIMITIVE_INDEX,
                naga::BuiltIn::Barycentric { .. } => features |= F::SHADER_BARYCENTRICS,
                naga::BuiltIn::ViewIndex => features |= F::MULTIVIEW,
                naga::BuiltIn::DrawIndex => features |= F::SHADER_DRAW_INDEX,
                naga::BuiltIn::SampleIndex => downlevel |= Df::MULTISAMPLED_SHADING,
                naga::BuiltIn::NumSubgroups
                | naga::BuiltIn::SubgroupId
                | naga::BuiltIn::SubgroupSize
                | naga::BuiltIn::SubgroupInvocationId => features |= F::SUBGROUP,
                _ => {}
            },
        }
    }
    (features, downlevel)
}

pub fn check_color_attachment_count(
    num_attachments: usize,
    limit: u32,
) -> Result<(), ColorAttachmentError> {
    let limit = usize::try_from(limit).unwrap();
    if num_attachments > limit {
        return Err(ColorAttachmentError::TooMany {
            given: num_attachments,
            limit,
        });
    }

    Ok(())
}

/// Validate a list of color attachment formats against `maxColorAttachmentBytesPerSample`.
///
/// The color attachments can be from a render pass descriptor or a pipeline descriptor.
///
/// Implements <https://gpuweb.github.io/gpuweb/#abstract-opdef-calculating-color-attachment-bytes-per-sample>.
pub fn validate_color_attachment_bytes_per_sample(
    attachment_formats: impl IntoIterator<Item = wgt::TextureFormat>,
    limit: u32,
) -> Result<(), ColorAttachmentError> {
    let mut total_bytes_per_sample: u32 = 0;
    for format in attachment_formats {
        let byte_cost = format.target_pixel_byte_cost().unwrap();
        let alignment = format.target_component_alignment().unwrap();

        total_bytes_per_sample = total_bytes_per_sample.next_multiple_of(alignment);
        total_bytes_per_sample += byte_cost;
    }

    if total_bytes_per_sample > limit {
        return Err(ColorAttachmentError::TooManyBytesPerSample {
            total: total_bytes_per_sample,
            limit,
        });
    }

    Ok(())
}

#[derive(Clone, Debug, Error)]
pub enum InvalidWorkgroupSizeError {
    #[error(
        "Workgroup size {dimensions:?} ({total} total invocations) must be less or equal to \
        the per-dimension limit `Limits::{per_dimension_limits_desc}` of {per_dimension_limits:?} \
        and the total invocation limit `Limits::{total_limit_desc}` of {total_limit}"
    )]
    LimitExceeded {
        dimensions: [u32; 3],
        per_dimension_limits: [u32; 3],
        per_dimension_limits_desc: &'static str,
        total: u32,
        total_limit: u32,
        total_limit_desc: &'static str,
    },
    #[error("Workgroup sizes {dimensions:?} must be positive")]
    Zero { dimensions: [u32; 3] },
}

/// A helper type for avoiding argument order mistakes when calling
/// [`Self::check_and_compute_total_invocations`].
#[derive(Clone, Debug)]
pub(crate) struct WorkgroupSizeCheck<'a> {
    pub dimensions: &'a [u32; 3],
    pub per_dimension_limits: &'a [u32; 3],
    pub per_dimension_limits_desc: &'static str,
    pub total_limit: u32,
    pub total_limit_desc: &'static str,
}

impl WorkgroupSizeCheck<'_> {
    /// Check X/Y/Z workgroup sizes against per-dimension and overall limits.
    ///
    /// This function does not check that the sizes are non-zero. In a dispatch, it is legal for
    /// the size to be zero. In shader or pipeline creation, it is an error for the size to be
    /// zero, and the caller must check that.
    pub(crate) fn check_and_compute_total_invocations(
        self,
    ) -> Result<u32, InvalidWorkgroupSizeError> {
        let Self {
            dimensions,
            per_dimension_limits,
            per_dimension_limits_desc,
            total_limit,
            total_limit_desc,
        } = self;

        let total = dimensions
            .iter()
            .fold(1u32, |total, &dim| total.saturating_mul(dim));

        let invalid_total_invocations = total > total_limit;

        let dimension_too_large = dimensions
            .iter()
            .zip(per_dimension_limits.iter())
            .any(|(dim, limit)| dim > limit);

        if invalid_total_invocations || dimension_too_large {
            Err(InvalidWorkgroupSizeError::LimitExceeded {
                dimensions: *dimensions,
                per_dimension_limits: *per_dimension_limits,
                per_dimension_limits_desc,
                total,
                total_limit,
                total_limit_desc,
            })
        } else {
            Ok(total)
        }
    }
}

pub enum ShaderStageForValidation {
    Vertex {
        topology: wgt::PrimitiveTopology,
        compare_function: Option<wgt::CompareFunction>,
    },
    Mesh,
    Fragment {
        dual_source_blending: bool,
        has_depth_attachment: bool,
    },
    Compute,
    Task,
    RayGeneration,
    Miss,
    ClosestHit {
        triangle: bool,
    },
    AnyHit {
        triangle: bool,
    },
}

impl ShaderStageForValidation {
    pub fn to_naga(&self) -> naga::ShaderStage {
        match self {
            Self::Vertex { .. } => naga::ShaderStage::Vertex,
            Self::Mesh => naga::ShaderStage::Mesh,
            Self::Fragment { .. } => naga::ShaderStage::Fragment,
            Self::Compute => naga::ShaderStage::Compute,
            Self::Task => naga::ShaderStage::Task,
            Self::RayGeneration => naga::ShaderStage::RayGeneration,
            Self::Miss => naga::ShaderStage::Miss,
            Self::AnyHit { .. } => naga::ShaderStage::AnyHit,
            Self::ClosestHit { .. } => naga::ShaderStage::ClosestHit,
        }
    }

    pub fn to_wgt_bit(&self) -> wgt::ShaderStages {
        match self {
            Self::Vertex { .. } => wgt::ShaderStages::VERTEX,
            Self::Mesh => wgt::ShaderStages::MESH,
            Self::Fragment { .. } => wgt::ShaderStages::FRAGMENT,
            Self::Compute => wgt::ShaderStages::COMPUTE,
            Self::Task => wgt::ShaderStages::TASK,
            Self::RayGeneration => wgt::ShaderStages::RAY_GENERATION,
            Self::Miss => wgt::ShaderStages::MISS,
            Self::AnyHit { .. } => wgt::ShaderStages::ANY_HIT,
            Self::ClosestHit { .. } => wgt::ShaderStages::CLOSEST_HIT,
        }
    }
}
