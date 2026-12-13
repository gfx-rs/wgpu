// Ray tracing
// Major missing optimizations (no api surface changes needed):
// - use custom tracker to track build state
// - lazy instance buffer allocation
// - maybe share scratch and instance staging buffer allocation
// - partial instance buffer uploads (api surface already designed with this in mind)
// - Batch BLAS read-backs (if it shows up in performance).
// - ([non performance] extract function in build (rust function extraction with guards is a pain))

use alloc::{boxed::Box, sync::Arc, vec::Vec};

use bit_vec::BitVec;
#[cfg(feature = "serde")]
use macro_rules_attribute::apply;
use thiserror::Error;
use wgt::{
    error::{ErrorType, WebGpuError},
    AccelerationStructureGeometryFlags, BufferAddress, IndexFormat, VertexFormat,
};

#[cfg(feature = "serde")]
use crate::command::serde_object_reference_struct;
use crate::{
    command::{ArcReferences, EncoderStateError, ReferenceType},
    device::{DeviceError, MissingFeatures},
    resource::{
        self, Blas, BlasCompactCallback, BlasPrepareCompactResult, DestroyedResourceError,
        InvalidResourceError, MissingBufferUsageError, ResourceErrorIdent, Tlas,
    },
};

#[derive(Clone, Debug, Error)]
pub enum CreateBlasError {
    #[error(transparent)]
    Device(#[from] DeviceError),
    #[error(transparent)]
    MissingFeatures(#[from] MissingFeatures),
    #[error(
        "Only one of 'index_count' and 'index_format' was provided (either provide both or none)"
    )]
    MissingIndexData,
    #[error("Provided format was not within allowed formats. Provided format: {0:?}. Allowed formats: {1:?}")]
    InvalidVertexFormat(VertexFormat, Vec<VertexFormat>),
    #[error("Limit `max_blas_geometry_count` is {0}, but the BLAS had {1} geometries")]
    TooManyGeometries(u32, u32),
    #[error(
        "Limit `max_blas_primitive_count` is {0}, but the BLAS had a maximum of {1} primitives"
    )]
    TooManyPrimitives(u32, u32),
}

impl WebGpuError for CreateBlasError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::Device(e) => e.webgpu_error_type(),
            Self::MissingFeatures(e) => e.webgpu_error_type(),
            Self::MissingIndexData
            | Self::InvalidVertexFormat(..)
            | Self::TooManyGeometries(..)
            | Self::TooManyPrimitives(..) => ErrorType::Validation,
        }
    }
}

#[derive(Clone, Debug, Error)]
pub enum CreateTlasError {
    #[error(transparent)]
    Device(#[from] DeviceError),
    #[error(transparent)]
    MissingFeatures(#[from] MissingFeatures),
    #[error("Flag {0:?} is not allowed on a TLAS")]
    DisallowedFlag(wgt::AccelerationStructureFlags),
    #[error("Limit `max_tlas_instance_count` is {0}, but the TLAS had a maximum of {1} instances")]
    TooManyInstances(u32, u32),
}

impl WebGpuError for CreateTlasError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::Device(e) => e.webgpu_error_type(),
            Self::MissingFeatures(e) => e.webgpu_error_type(),
            Self::DisallowedFlag(..) | Self::TooManyInstances(..) => ErrorType::Validation,
        }
    }
}

/// Error encountered while attempting to do a copy on a command encoder.
#[derive(Clone, Debug, Error)]
pub enum BuildAccelerationStructureError {
    #[error(transparent)]
    EncoderState(#[from] EncoderStateError),

    #[error(transparent)]
    Device(#[from] DeviceError),

    #[error(transparent)]
    InvalidResource(#[from] InvalidResourceError),

    #[error(transparent)]
    DestroyedResource(#[from] DestroyedResourceError),

    #[error(transparent)]
    MissingBufferUsage(#[from] MissingBufferUsageError),

    #[error(transparent)]
    MissingFeatures(#[from] MissingFeatures),

    #[error(
        "Data range of {region_size} B starting at offset {offset} would overrun the size {buffer_size} of buffer {buffer_ident:?}"
    )]
    InsufficientBufferSize {
        buffer_ident: ResourceErrorIdent,
        offset: BufferAddress,
        region_size: BufferAddress,
        buffer_size: BufferAddress,
    },

    #[error(
        "Offset {offset}, computed as {count} times {stride} B, exceeds the maximum addressable offset 2^32 - 1 within buffer {buffer_ident:?}"
    )]
    OffsetLimitedTo4GB {
        buffer_ident: ResourceErrorIdent,
        offset: BufferAddress,
        count: BufferAddress,
        stride: BufferAddress,
    },

    #[error("Buffer {0:?} associated offset doesn't align with the index type")]
    UnalignedIndexBufferOffset(ResourceErrorIdent),

    #[error("Buffer {0:?} associated offset is unaligned")]
    UnalignedTransformBufferOffset(ResourceErrorIdent),

    #[error("Buffer {0:?} associated index count not divisible by 3 (count: {1}")]
    InvalidIndexCount(ResourceErrorIdent, u32),

    #[error("Buffer {0:?} associated data contains None")]
    MissingAssociatedData(ResourceErrorIdent),

    #[error(
        "Blas {0:?} build sizes to may be greater than the descriptor at build time specified"
    )]
    IncompatibleBlasBuildSizes(ResourceErrorIdent),

    #[error("Blas {0:?} flags are different, creation flags: {1:?}, provided: {2:?}")]
    IncompatibleBlasFlags(
        ResourceErrorIdent,
        AccelerationStructureGeometryFlags,
        AccelerationStructureGeometryFlags,
    ),

    #[error("Blas {0:?} build vertex count is greater than creation count (needs to be less than or equal to), creation: {1:?}, build: {2:?}")]
    IncompatibleBlasVertexCount(ResourceErrorIdent, u32, u32),

    #[error("Blas {0:?} vertex formats are different, creation format: {1:?}, provided: {2:?}")]
    DifferentBlasVertexFormats(ResourceErrorIdent, VertexFormat, VertexFormat),

    #[error("Blas {0:?} stride was required to be at least {1} but stride given was {2}")]
    VertexStrideTooSmall(ResourceErrorIdent, u64, u64),

    #[error("Blas {0:?} stride was required to be a multiple of {1} but stride given was {2}")]
    VertexStrideUnaligned(ResourceErrorIdent, u64, u64),

    #[error("Blas {0:?} index count was provided at creation or building, but not the other")]
    BlasIndexCountProvidedMismatch(ResourceErrorIdent),

    #[error("Blas {0:?} build index count is greater than creation count (needs to be less than or equal to), creation: {1:?}, build: {2:?}")]
    IncompatibleBlasIndexCount(ResourceErrorIdent, u32, u32),

    #[error("Blas {0:?} index formats are different, creation format: {1:?}, provided: {2:?}")]
    DifferentBlasIndexFormats(ResourceErrorIdent, Option<IndexFormat>, Option<IndexFormat>),

    #[error("Blas {0:?} is compacted and so cannot be built")]
    CompactedBlas(ResourceErrorIdent),

    #[error("Blas {0:?} build sizes require index buffer but none was provided")]
    MissingIndexBuffer(ResourceErrorIdent),

    #[error("Tlas {0:?} instance {1} contains an invalid custom data (more than 24bits)")]
    TlasInvalidCustomData(ResourceErrorIdent, usize),

    #[error(
        "Tlas {0:?} has {1} active instances but only {2} are allowed as specified by the descriptor at creation"
    )]
    TlasInstanceCountExceeded(ResourceErrorIdent, u32, u32),

    #[error("Blas {0:?} has flag USE_TRANSFORM but the transform buffer is missing")]
    TransformMissing(ResourceErrorIdent),

    #[error("Blas {0:?} is missing the flag USE_TRANSFORM but the transform buffer is set")]
    UseTransformMissing(ResourceErrorIdent),
    #[error(
        "Tlas {0:?} dependent {1:?} is missing AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN"
    )]
    TlasDependentMissingVertexReturn(ResourceErrorIdent, ResourceErrorIdent),

    #[error("Blas {0:?} geometry kind at creation does not match build (triangles vs AABBs)")]
    BlasGeometryKindMismatch(ResourceErrorIdent),

    #[error(
        "Blas {0:?} build AABB primitive count is greater than creation count (creation: {1}, build: {2})"
    )]
    IncompatibleBlasAabbPrimitiveCount(ResourceErrorIdent, u32, u32),

    #[error("Blas {0:?} AABB primitive offset must be a multiple of 8")]
    UnalignedAabbPrimitiveOffset(ResourceErrorIdent),

    #[error("Blas {0:?} AABB stride is invalid (must be >= {1} and a multiple of 8)")]
    InvalidAabbStride(ResourceErrorIdent, BufferAddress),
    #[error(
        "Tlas {0:?} instance {1} contains an intersection index {2} which is greater than 2^24 - 1"
    )]
    TlasInvalidIntersectionIndex(ResourceErrorIdent, usize, u32),

    #[error("{0:?} is built more than once in a single build call")]
    DuplicateAccelerationStructure(ResourceErrorIdent),

    #[error("{0:?} is updated, but was not created with AccelerationStructureFlags::ALLOW_UPDATE")]
    UpdateWithoutAllowUpdate(ResourceErrorIdent),

    #[error("Tlas instance has invalid flags {0:?}")]
    TlasInstanceFlagsInvalid(wgt::AccelerationStructureInstanceFlags),
}

impl WebGpuError for BuildAccelerationStructureError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::EncoderState(e) => e.webgpu_error_type(),
            Self::Device(e) => e.webgpu_error_type(),
            Self::InvalidResource(e) => e.webgpu_error_type(),
            Self::DestroyedResource(e) => e.webgpu_error_type(),
            Self::MissingBufferUsage(e) => e.webgpu_error_type(),
            Self::MissingFeatures(e) => e.webgpu_error_type(),
            Self::InsufficientBufferSize { .. }
            | Self::OffsetLimitedTo4GB { .. }
            | Self::UnalignedIndexBufferOffset(..)
            | Self::UnalignedTransformBufferOffset(..)
            | Self::InvalidIndexCount(..)
            | Self::MissingAssociatedData(..)
            | Self::IncompatibleBlasBuildSizes(..)
            | Self::IncompatibleBlasFlags(..)
            | Self::IncompatibleBlasVertexCount(..)
            | Self::DifferentBlasVertexFormats(..)
            | Self::VertexStrideTooSmall(..)
            | Self::VertexStrideUnaligned(..)
            | Self::BlasIndexCountProvidedMismatch(..)
            | Self::IncompatibleBlasIndexCount(..)
            | Self::DifferentBlasIndexFormats(..)
            | Self::CompactedBlas(..)
            | Self::MissingIndexBuffer(..)
            | Self::TlasInvalidCustomData(..)
            | Self::TlasInstanceCountExceeded(..)
            | Self::TransformMissing(..)
            | Self::UseTransformMissing(..)
            | Self::TlasDependentMissingVertexReturn(..)
            | Self::TlasInvalidIntersectionIndex(..)
            | Self::BlasGeometryKindMismatch(..)
            | Self::IncompatibleBlasAabbPrimitiveCount(..)
            | Self::DuplicateAccelerationStructure(..)
            | Self::UpdateWithoutAllowUpdate(..)
            | Self::UnalignedAabbPrimitiveOffset(..)
            | Self::InvalidAabbStride(..)
            | Self::TlasInstanceFlagsInvalid(..) => ErrorType::Validation,
        }
    }
}

#[derive(Clone, Debug, Error)]
pub enum ValidateAsActionsError {
    #[error(transparent)]
    DestroyedResource(#[from] DestroyedResourceError),

    #[error("Tlas {0:?} is used before it is built")]
    UsedUnbuiltTlas(ResourceErrorIdent),

    #[error("Blas {0:?} is used before it is built (in Tlas {1:?})")]
    UsedUnbuiltBlas(ResourceErrorIdent, ResourceErrorIdent),

    #[error("Blas {0:?} is newer than the containing Tlas {1:?}")]
    BlasNewerThenTlas(ResourceErrorIdent, ResourceErrorIdent),

    #[error("{0:?} is updated, but it was not built through `build_acceleration_structures` before, or its last build had different inputs")]
    InvalidUpdateSource(ResourceErrorIdent),

    #[error("Tlas {0:?} has an intersection index {1:?} out of bounds of the length of the intersection array {2:?}")]
    TlasIntersectionInvalid(ResourceErrorIdent, u32, u32),

    #[error("An instance of Tlas {0:?} requires an intersection type of {1:?} for index {2}, but got {3:?}")]
    TlasInstancesIntersectionIndicesDiffer(
        ResourceErrorIdent,
        crate::ray_tracing_pipeline::RayTracingIntersectionType,
        u32,
        Option<crate::ray_tracing_pipeline::RayTracingIntersectionType>,
    ),
}

impl WebGpuError for ValidateAsActionsError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::DestroyedResource(e) => e.webgpu_error_type(),
            Self::UsedUnbuiltTlas(..)
            | Self::UsedUnbuiltBlas(..)
            | Self::BlasNewerThenTlas(..)
            | Self::InvalidUpdateSource(..)
            | Self::TlasIntersectionInvalid(..)
            | Self::TlasInstancesIntersectionIndicesDiffer(..) => ErrorType::Validation,
        }
    }
}

#[derive(Debug)]
pub struct BlasTriangleGeometry<'a, Buffer = Arc<resource::Buffer>> {
    pub size: &'a wgt::BlasTriangleGeometrySizeDescriptor,
    pub vertex_buffer: Buffer,
    pub index_buffer: Option<Buffer>,
    pub transform_buffer: Option<Buffer>,
    pub first_vertex: u32,
    pub vertex_stride: BufferAddress,
    pub first_index: Option<u32>,
    pub transform_buffer_offset: Option<BufferAddress>,
}

#[derive(Debug)]
pub struct BlasAabbGeometry<'a, Buffer = Arc<resource::Buffer>> {
    pub size: &'a wgt::BlasAABBGeometrySizeDescriptor,
    pub stride: BufferAddress,
    pub aabb_buffer: Buffer,
    pub primitive_offset: u32,
}

pub enum BlasGeometries<'a, Buffer = Arc<resource::Buffer>> {
    TriangleGeometries(Box<dyn Iterator<Item = BlasTriangleGeometry<'a, Buffer>> + 'a>),
    AabbGeometries(Box<dyn Iterator<Item = BlasAabbGeometry<'a, Buffer>> + 'a>),
}

pub struct BlasBuildEntry<'a, Blas = Arc<resource::Blas>, Buffer = Arc<resource::Buffer>> {
    pub blas: Blas,
    pub geometries: BlasGeometries<'a, Buffer>,
    pub mode: wgt::AccelerationStructureBuildMode,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TlasBuildEntry<Tlas = Arc<resource::Tlas>, Buffer = Arc<resource::Buffer>> {
    pub tlas: Tlas,
    pub instance_buffer: Buffer,
    pub instance_count: u32,
}

#[derive(Debug)]
pub struct TlasInstance<'a, Blas = Arc<resource::Blas>> {
    pub blas: Blas,
    pub transform: &'a [f32; 12],
    pub custom_data: u32,
    pub mask: u8,
    pub intersection_index: u32,
}

pub struct TlasPackage<'a, Tlas = Arc<resource::Tlas>, Blas = Arc<resource::Blas>> {
    pub tlas: Tlas,
    pub instances: Box<dyn Iterator<Item = Option<TlasInstance<'a, Blas>>> + 'a>,
    pub lowest_unmodified: u32,
    pub mode: wgt::AccelerationStructureBuildMode,
}

/// The parts of a BLAS build that an update must not change, and that are not already fixed by
/// validation against the creation descriptor (geometry kind, formats, flags, transform use).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BlasGeometrySignature {
    Triangles {
        vertex_count: u32,
        index_count: Option<u32>,
        vertex_stride: BufferAddress,
    },
    Aabbs {
        primitive_count: u32,
        stride: BufferAddress,
    },
}

pub(crate) type BlasBuildSignature = Arc<[BlasGeometrySignature]>;

#[derive(Debug, Clone)]
pub(crate) struct BlasBuild {
    pub blas: Arc<Blas>,
    /// `None` if this build can never be the source of an update.
    pub signature: Option<BlasBuildSignature>,
    pub update: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct TlasBuild {
    pub tlas: Arc<Tlas>,
    pub dependencies: Vec<Arc<Blas>>,
    pub max_intersection_idx: Option<u32>,
    pub required_intersection_types: Vec<resource::TlasIntersectionType>,
    /// Which instance slots were `Some`, or `None` if this build can never be the source of an
    /// update.
    ///
    /// An update must fill the same slots as the build it updates, not just the same number of
    /// them. This keeps updates valid if empty slots are ever passed to the backend as inactive
    /// instances, because an update must not change which instances are active.
    pub active_instances: Option<BitVec>,
    pub update: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct AsBuild {
    pub blas_s_built: Vec<BlasBuild>,
    pub tlas_s_built: Vec<TlasBuild>,
}

impl AsBuild {
    pub(crate) fn with_capacity(blas: usize, tlas: usize) -> Self {
        Self {
            blas_s_built: Vec::with_capacity(blas),
            tlas_s_built: Vec::with_capacity(tlas),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum AsAction {
    Build(AsBuild),
    /// A [`Tlas`] has been bound and used by any pass. The [`Blas`]es it
    /// was built with must be validated to have not been built after the
    /// [`Tlas`] as backends have undefined behaviour on this (it would
    /// cause AABBs to be incorrect, etc.)
    BindTlas(Arc<Tlas>),
    /// A [`RayTracingPipeline`] has had a `trace_rays` call on it.
    /// This [`Tlas`] has been put in a bindgroup, and so the validation
    /// must ensure that the maximum intersection index in the [`Tlas`] is
    /// less than the length of the intersection group array and that the
    /// types of the [`Blas`]es are the same as those of the
    /// [`RayTracingPipeline`].
    ///
    /// [`RayTracingPipeline`]: crate::ray_tracing_pipeline::RayTracingPipeline
    TraceTlas(
        Arc<Tlas>,
        Arc<[crate::ray_tracing_pipeline::RayTracingIntersectionType]>,
    ),
}

/// Like [`BlasTriangleGeometry`], but with owned data.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", apply(serde_object_reference_struct))]
pub struct OwnedBlasTriangleGeometry<R: ReferenceType> {
    pub size: wgt::BlasTriangleGeometrySizeDescriptor,
    pub vertex_buffer: R::Buffer,
    pub index_buffer: Option<R::Buffer>,
    pub transform_buffer: Option<R::Buffer>,
    pub first_vertex: u32,
    pub vertex_stride: BufferAddress,
    pub first_index: Option<u32>,
    pub transform_buffer_offset: Option<BufferAddress>,
}

pub type ArcBlasTriangleGeometry = OwnedBlasTriangleGeometry<ArcReferences>;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", apply(serde_object_reference_struct))]
pub struct OwnedBlasAabbGeometry<R: ReferenceType> {
    pub size: wgt::BlasAABBGeometrySizeDescriptor,
    pub stride: BufferAddress,
    pub aabb_buffer: R::Buffer,
    pub primitive_offset: u32,
}

pub type ArcBlasAabbGeometry = OwnedBlasAabbGeometry<ArcReferences>;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", apply(serde_object_reference_struct))]
pub enum OwnedBlasGeometries<R: ReferenceType> {
    TriangleGeometries(Vec<OwnedBlasTriangleGeometry<R>>),
    AabbGeometries(Vec<OwnedBlasAabbGeometry<R>>),
}

pub type ArcBlasGeometries = OwnedBlasGeometries<ArcReferences>;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", apply(serde_object_reference_struct))]
pub struct OwnedBlasBuildEntry<R: ReferenceType> {
    pub blas: R::Blas,
    pub geometries: OwnedBlasGeometries<R>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub mode: wgt::AccelerationStructureBuildMode,
}

pub type ArcBlasBuildEntry = OwnedBlasBuildEntry<ArcReferences>;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", apply(serde_object_reference_struct))]
pub struct OwnedTlasInstance<R: ReferenceType> {
    pub blas: R::Blas,
    pub transform: [f32; 12],
    pub custom_data: u32,
    pub mask: u8,
    pub intersection_index: u32,
    pub flags: wgt::AccelerationStructureInstanceFlags,
}

pub type ArcTlasInstance = OwnedTlasInstance<ArcReferences>;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", apply(serde_object_reference_struct))]
pub struct OwnedTlasPackage<R: ReferenceType> {
    pub tlas: R::Tlas,
    pub instances: Vec<Option<OwnedTlasInstance<R>>>,
    pub lowest_unmodified: u32,
    #[cfg_attr(feature = "serde", serde(default))]
    pub mode: wgt::AccelerationStructureBuildMode,
}

pub type ArcTlasPackage = OwnedTlasPackage<ArcReferences>;

/// [`BlasTriangleGeometry`], without the resources.
#[derive(Debug, Clone)]
pub struct BlasTriangleGeometryInfo {
    pub size: wgt::BlasTriangleGeometrySizeDescriptor,
    pub first_vertex: u32,
    pub vertex_stride: BufferAddress,
    pub first_index: Option<u32>,
    pub transform_buffer_offset: Option<BufferAddress>,
}

#[derive(Clone, Debug, Error)]
pub enum BlasPrepareCompactError {
    #[error(transparent)]
    Device(#[from] DeviceError),
    #[error(transparent)]
    InvalidResource(#[from] InvalidResourceError),
    #[error("Compaction is already being prepared")]
    CompactionPreparingAlready,
    #[error("Cannot compact an already compacted BLAS")]
    DoubleCompaction,
    #[error("BLAS is not yet built")]
    NotBuilt,
    #[error("BLAS does not support compaction (is AccelerationStructureFlags::ALLOW_COMPACTION missing?)")]
    CompactionUnsupported,
}

impl WebGpuError for BlasPrepareCompactError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::Device(e) => e.webgpu_error_type(),
            Self::InvalidResource(e) => e.webgpu_error_type(),
            Self::CompactionPreparingAlready
            | Self::DoubleCompaction
            | Self::NotBuilt
            | Self::CompactionUnsupported => ErrorType::Validation,
        }
    }
}

#[derive(Clone, Debug, Error)]
pub enum CompactBlasError {
    #[error(transparent)]
    Encoder(#[from] EncoderStateError),

    #[error(transparent)]
    Device(#[from] DeviceError),

    #[error(transparent)]
    InvalidResource(#[from] InvalidResourceError),

    #[error(transparent)]
    DestroyedResource(#[from] DestroyedResourceError),

    #[error(transparent)]
    MissingFeatures(#[from] MissingFeatures),

    #[error("BLAS was not prepared for compaction")]
    BlasNotReady,
}

impl WebGpuError for CompactBlasError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::Encoder(e) => e.webgpu_error_type(),
            Self::Device(e) => e.webgpu_error_type(),
            Self::InvalidResource(e) => e.webgpu_error_type(),
            Self::DestroyedResource(e) => e.webgpu_error_type(),
            Self::MissingFeatures(e) => e.webgpu_error_type(),
            Self::BlasNotReady => ErrorType::Validation,
        }
    }
}

pub type BlasCompactReadyPendingClosure = (Option<BlasCompactCallback>, BlasPrepareCompactResult);
