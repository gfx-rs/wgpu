use crate::*;

/// Handle to a compute pipeline.
///
/// A `ComputePipeline` object represents a compute pipeline and its single shader stage.
/// It can be created with [`Device::create_compute_pipeline`].
///
/// Corresponds to [WebGPU `GPUComputePipeline`](https://gpuweb.github.io/gpuweb/#compute-pipeline).
#[derive(Debug, Clone)]
pub struct ComputePipeline {
    pub(crate) inner: dispatch::DispatchComputePipeline,
}
#[cfg(send_sync)]
static_assertions::assert_impl_all!(ComputePipeline: Send, Sync);

crate::cmp::impl_eq_ord_hash_proxy!(ComputePipeline => .inner);

impl ComputePipeline {
    /// Returns whether this object belongs to the exact wgpu-core logical device.
    #[cfg(wgpu_core)]
    pub fn belongs_to_device(&self, device: &Device) -> bool {
        use wgc::resource::ParentDevice as _;
        let Some(resource) = self.inner.as_core_opt() else {
            return false;
        };
        let Some(device) = device.inner.as_core_opt() else {
            return false;
        };
        alloc::sync::Arc::ptr_eq(resource.as_core().device(), &device.as_core())
    }

    /// Access the backend compute pipeline while retaining its owner.
    ///
    /// # Safety
    /// The raw pipeline must not be destroyed and all HAL requirements must be upheld.
    #[cfg(wgpu_core)]
    pub unsafe fn as_hal<A: hal::Api>(
        &self,
    ) -> Option<impl core::ops::Deref<Target = A::ComputePipeline> + WasmNotSendSync> {
        unsafe { self.inner.as_core_opt()?.as_hal::<A>() }
    }

    /// Get an object representing the bind group layout at a given index.
    ///
    /// If this pipeline was created with a [default layout][ComputePipelineDescriptor::layout],
    /// then bind groups created with the returned `BindGroupLayout` can only be used with this
    /// pipeline.
    ///
    /// This method will raise a validation error if there is no bind group layout at `index`.
    pub fn get_bind_group_layout(&self, index: u32) -> BindGroupLayout {
        let bind_group = self.inner.get_bind_group_layout(index);
        BindGroupLayout { inner: bind_group }
    }

    /// Get the subgroup size of the compute pipeline.
    ///
    /// Returns `None` unless [`Features::COMPUTE_PIPELINE_SUBGROUP_SIZE`] is enabled on the device.
    /// On Metal the value is
    /// [`threadExecutionWidth`](https://developer.apple.com/documentation/metal/mtlcomputepipelinestate/threadexecutionwidth).
    pub fn get_subgroup_size(&self) -> Option<u32> {
        self.inner.get_subgroup_size()
    }

    #[cfg(custom)]
    /// Returns custom implementation of ComputePipeline (if custom backend and is internally T)
    pub fn as_custom<T: custom::ComputePipelineInterface>(&self) -> Option<&T> {
        self.inner.as_custom()
    }
}

#[cfg(wgpu_core)]
impl ComputePipeline {
    /// Create a new compute pipeline of wgpu from a wgpu-core compute pipeline.
    ///
    /// # Arguments
    ///
    /// - `core_compute_pipeline` - wgpu-core compute pipeline.
    pub fn from_core(
        core_compute_pipeline: alloc::sync::Arc<wgc::pipeline::ComputePipeline>,
    ) -> Self {
        Self {
            inner: crate::backend::wgpu_core::CoreComputePipeline::from_core(core_compute_pipeline)
                .into(),
        }
    }

    /// Returns the underlying wgpu-core compute pipeline if this `ComputePipeline` is on the wgpu-core backend, otherwise `None`.
    pub fn as_core(&self) -> Option<alloc::sync::Arc<wgc::pipeline::ComputePipeline>> {
        self.inner.as_core_opt().map(|cp| cp.as_core())
    }
}

/// Describes a compute pipeline.
///
/// For use with [`Device::create_compute_pipeline`].
///
/// Corresponds to [WebGPU `GPUComputePipelineDescriptor`](
/// https://gpuweb.github.io/gpuweb/#dictdef-gpucomputepipelinedescriptor).
#[derive(Clone, Debug)]
pub struct ComputePipelineDescriptor<'a> {
    /// Debug label of the pipeline. This will show up in graphics debuggers for easy identification.
    pub label: Label<'a>,
    /// The layout of bind groups for this pipeline.
    ///
    /// If this is set, then [`Device::create_compute_pipeline`] will raise a validation error if
    /// the layout doesn't match what the shader module(s) expect.
    ///
    /// Using the same [`PipelineLayout`] for many [`RenderPipeline`] or [`ComputePipeline`]
    /// pipelines guarantees that you don't have to rebind any resources when switching between
    /// those pipelines.
    ///
    /// ## Default pipeline layout
    ///
    /// If `layout` is `None`, then the pipeline has a [default layout] created and used instead.
    /// The default layout is deduced from the shader modules.
    ///
    /// You can use [`ComputePipeline::get_bind_group_layout`] to create bind groups for use with
    /// the default layout. However, these bind groups cannot be used with any other pipelines. This
    /// is convenient for simple pipelines, but using an explicit layout is recommended in most
    /// cases.
    ///
    /// [default layout]: https://www.w3.org/TR/webgpu/#default-pipeline-layout
    pub layout: Option<&'a PipelineLayout>,
    /// The compiled shader module for this stage.
    pub module: &'a ShaderModule,
    /// The name of the entry point in the compiled shader to use.
    ///
    /// If [`Some`], there must be a compute shader entry point with this name in `module`.
    /// Otherwise, expect exactly one compute shader entry point in `module`, which will be
    /// selected.
    // NOTE: keep phrasing in sync. with `FragmentState::entry_point`
    // NOTE: keep phrasing in sync. with `VertexState::entry_point`
    // NOTE: keep phrasing in sync. with `RayTracingStage::entry_point`
    pub entry_point: Option<&'a str>,
    /// Advanced options for when this pipeline is compiled
    ///
    /// This implements `Default`, and for most users can be set to `Default::default()`
    pub compilation_options: PipelineCompilationOptions<'a>,
    /// The pipeline cache to use when creating this pipeline.
    pub cache: Option<&'a PipelineCache>,
}
#[cfg(send_sync)]
static_assertions::assert_impl_all!(ComputePipelineDescriptor<'_>: Send, Sync);
