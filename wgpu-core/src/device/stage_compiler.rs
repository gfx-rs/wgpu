/*! The [`StageCompiler`] type, for validating and compiling programmable stages. */

use alloc::{
    borrow::Cow,
    boxed::Box,
    string::{String, ToString as _},
    sync::Arc,
};
use core::mem::ManuallyDrop;

use crate::{
    binding_model::PipelineLayout,
    device::Device,
    hal_label,
    pipeline::{self, CreatePipelineError, ShaderModuleState},
    resource::ParentDevice as _,
    validation,
};

/// State for validating and compiling a pipeline's programmable stages.
///
/// Lifecycle:
///
/// -   Call [`StageCompiler::new`] to begin building a pipeline.
///
/// -   For each programmable stage, in processing order:
///
///     -   Call [`StageCompiler::compile`] to validate the stage and compile a
///         hal module for it. On success, this updates the IO tracking to
///         reflect the stage's outputs and returns a [`CompiledStage`] owning
///         the hal module. (For passthrough shaders, this just borrows a
///         reference to the provided hal module.)
///
/// -   Construct your `wgpu_hal` pipeline, populating the descriptor with
///     [`wgpu_hal::ProgrammableStage`]s obtained by calling [`to_hal`] on each
///     `CompiledStage`.
///
/// -   Drop the `CompiledStage` values, to free any hal shader modules we
///     generated just for this pipeline.
///
/// [`to_hal`]: CompiledStage::to_hal
pub(super) struct StageCompiler<'d> {
    device: &'d Arc<Device>,

    /// The primitive topology for render and mesh pipelines. `None` on compute pipelines.
    primitive_topology: Option<wgt::PrimitiveTopology>,

    /// Resource usage accumulated across all of the pipeline's stages.
    pub resources: validation::PipelineResources,

    /// The outputs of the most recently compiled stage.
    pub io: validation::StageIo,

    /// Stages checked against their Naga module's interface.
    pub validated: wgt::ShaderStages,
}

/// A validated pipeline stage, ready to be passed to `wgpu_hal`.
///
/// For non-passthrough modules, this owns some stage's hal module while we
/// create a pipeline that uses it. Call [`to_hal`] to borrow a
/// [`wgpu_hal::ProgrammableStage`] from this that you can use in the hal
/// pipeline descriptor.
///
/// [`to_hal`]: Self::to_hal
pub(super) struct CompiledStage<'a> {
    module: StageModule<'a>,
    pub entry_point: String,
    constants: Cow<'a, naga::back::PipelineConstants>,
    zero_initialize_workgroup_memory: bool,
}

/// A `wgpu_hal` shader module, either owned or borrowed.
///
/// For ordinary shader stages, this owns the hal module we generated especially
/// for that stage. For passthrough modules, this borrows a reference to the
/// provided hal module.
enum StageModule<'a> {
    Generated(Arc<GeneratedModule<'a>>),
    Passthrough(&'a dyn hal::DynShaderModule),
}

/// A `wgpu_hal` shader module generated at pipeline creation time.
///
/// Dropping this value takes care of destroying the hal module.
struct GeneratedModule<'a> {
    device: &'a Device,
    raw: ManuallyDrop<Box<dyn hal::DynShaderModule>>,
}

impl Drop for GeneratedModule<'_> {
    fn drop(&mut self) {
        // SAFETY: We never use `self.raw` again.
        let raw = unsafe { ManuallyDrop::take(&mut self.raw) };
        unsafe { self.device.raw().destroy_shader_module(raw) };
    }
}

impl<'d> StageCompiler<'d> {
    /// Begin validating a pipeline's stages.
    ///
    /// If `layout` is `None`, derive the pipeline's layout from its stages.
    /// The first stage's inputs are `inputs`.
    pub fn new(
        device: &'d Arc<Device>,
        layout: Option<Arc<PipelineLayout>>,
        inputs: validation::StageIo,
        primitive_topology: Option<wgt::PrimitiveTopology>,
    ) -> Self {
        let layout = match layout {
            Some(layout) => validation::BindingLayoutSource::Provided(layout),
            None => validation::BindingLayoutSource::new_derived(&device.limits),
        };
        Self {
            device,
            primitive_topology,
            resources: validation::PipelineResources::new(layout),
            io: inputs,
            validated: wgt::ShaderStages::empty(),
        }
    }

    /// Validate and compile the next stage of the pipeline.
    ///
    /// For Naga shader modules, validate the module using the provided override
    /// values, and generate a `wgpu_hal` shader module from it. Update `self`
    /// to reflect this stage's outputs and resource usage.
    ///
    /// Passthrough modules cannot be checked, and are an error if the
    /// pipeline's layout is being derived.
    ///
    /// In either case, on success, return a [`CompiledStage`] that owns (in the
    /// Naga case) or borrows (in the passthrough case) the hal module.
    pub fn compile<'a>(
        &mut self,
        desc: &'a pipeline::ProgrammableStageDescriptor<'_>,
        stage: validation::ShaderStageForValidation,
    ) -> Result<CompiledStage<'a>, CreatePipelineError>
    where
        'd: 'a,
    {
        let stage_bit = stage.to_wgt_bit();
        let stage_err = |error| CreatePipelineError::Stage {
            stage: stage_bit,
            error,
        };

        let shader_module = &desc.module;
        let state = shader_module
            .state()
            .map_err(Into::into)
            .map_err(stage_err)?;
        shader_module.same_device(self.device)?;

        let entry_point = shader_module
            .finalize_entry_point_name(stage.to_naga(), desc.entry_point.as_deref())
            .map_err(stage_err)?;

        match *state {
            ShaderModuleState::NagaModule {
                ref shader,
                runtime_checks,
            } => {
                let (module, info) = naga::back::pipeline_constants::process_overrides(
                    &shader.module,
                    &shader.info,
                    Some((stage.to_naga(), &entry_point)),
                    &desc.constants,
                )
                .map_err(|error| CreatePipelineError::PipelineConstants {
                    stage: stage_bit,
                    message: error.to_string(),
                })?;

                let naga_stage = stage.to_naga();
                let interface =
                    validation::Interface::new(&module, &info, self.device.limits.clone());
                self.io = interface
                    .check_stage(
                        &mut self.resources,
                        &entry_point,
                        stage,
                        core::mem::take(&mut self.io),
                        self.primitive_topology,
                    )
                    .map_err(stage_err)?;
                self.validated |= stage_bit;

                // This is an internal error, so it comes after all validation of the stage.
                let ep_index = module
                    .entry_points
                    .iter()
                    .position(|ep| ep.stage == naga_stage && ep.name == entry_point);
                if let Some(ep_index) = ep_index {
                    info.get_entry_point(ep_index)
                        .check_inlined_size()
                        .map_err(|error| CreatePipelineError::Internal {
                            stage: stage_bit,
                            message: error.to_string(),
                        })?;
                }

                // `process_overrides` returns a fresh copy when the module has overrides
                // or more than one entry point; otherwise these `into_owned` calls clone
                // it. That's not ideal: `wgpu_hal` doesn't actually need the `Module` or
                // `ModuleInfo` any more once it's created the pipeline, so it should be
                // satisfied with a borrow. But since `wgpu_hal::ShaderModule` owns its
                // contents, we can't avoid this until wgpu#10543 is fixed.
                let hal_shader = hal::ShaderInput::Naga(hal::NagaShader {
                    module: Cow::Owned(module.into_owned()),
                    info: info.into_owned(),
                    debug_source: shader.debug_source.clone(),
                });
                let hal_desc = hal::ShaderModuleDescriptor {
                    label: hal_label(
                        Some(shader_module.label.as_str()).filter(|label| !label.is_empty()),
                        self.device.instance_flags,
                    ),
                    runtime_checks,
                };
                let raw = unsafe {
                    self.device
                        .raw()
                        .create_shader_module(&hal_desc, hal_shader)
                }
                .map_err(|error| match error {
                    hal::ShaderError::Device(error) => {
                        CreatePipelineError::Device(self.device.handle_hal_error(error))
                    }
                    hal::ShaderError::Compilation(message) => CreatePipelineError::Internal {
                        stage: stage_bit,
                        message,
                    },
                })?;

                Ok(CompiledStage {
                    module: StageModule::Generated(Arc::new(GeneratedModule {
                        device: self.device,
                        raw: ManuallyDrop::new(raw),
                    })),
                    entry_point,
                    // The overrides have already been applied.
                    constants: Cow::Owned(Default::default()),
                    zero_initialize_workgroup_memory: desc.zero_initialize_workgroup_memory,
                })
            }
            ShaderModuleState::Passthrough { ref raw, .. } => {
                if let validation::BindingLayoutSource::Derived(_) = self.resources.layout {
                    return Err(CreatePipelineError::Implicit(
                        pipeline::ImplicitLayoutError::Passthrough(stage_bit),
                    ));
                }
                Ok(CompiledStage {
                    module: StageModule::Passthrough(&**raw),
                    entry_point,
                    constants: Cow::Borrowed(&desc.constants),
                    zero_initialize_workgroup_memory: desc.zero_initialize_workgroup_memory,
                })
            }
        }
    }

    /// Validate and compile a vertex + fragment stage pair together, sharing a single
    /// `wgpu_hal` shader module when both stages use the same override-free two-entry-point
    /// Naga module.
    pub fn compile_vertex_and_fragment<'a>(
        &mut self,
        vertex_desc: &'a pipeline::ProgrammableStageDescriptor<'_>,
        vertex_stage: validation::ShaderStageForValidation,
        fragment_desc: &'a pipeline::ProgrammableStageDescriptor<'_>,
        fragment_stage: validation::ShaderStageForValidation,
    ) -> Result<(CompiledStage<'a>, CompiledStage<'a>), CreatePipelineError>
    where
        'd: 'a,
    {
        if Arc::ptr_eq(&vertex_desc.module, &fragment_desc.module)
            && vertex_desc.constants.is_empty()
            && fragment_desc.constants.is_empty()
            && vertex_desc.zero_initialize_workgroup_memory
                == fragment_desc.zero_initialize_workgroup_memory
        {
            let shader_module = &vertex_desc.module;
            let vs_err = |error| CreatePipelineError::Stage {
                stage: wgt::ShaderStages::VERTEX,
                error,
            };
            let fs_err = |error| CreatePipelineError::Stage {
                stage: wgt::ShaderStages::FRAGMENT,
                error,
            };
            let state = shader_module.state().map_err(Into::into).map_err(vs_err)?;
            shader_module.same_device(self.device)?;

            if let ShaderModuleState::NagaModule {
                ref shader,
                runtime_checks,
            } = *state
            {
                if shader.module.overrides.is_empty() && shader.module.entry_points.len() == 2 {
                    let vs_ep = shader_module
                        .finalize_entry_point_name(
                            naga::ShaderStage::Vertex,
                            vertex_desc.entry_point.as_deref(),
                        )
                        .map_err(vs_err)?;
                    let fs_ep = shader_module
                        .finalize_entry_point_name(
                            naga::ShaderStage::Fragment,
                            fragment_desc.entry_point.as_deref(),
                        )
                        .map_err(fs_err)?;
                    if vs_ep != fs_ep {
                        let interface = validation::Interface::new(
                            &shader.module,
                            &shader.info,
                            self.device.limits.clone(),
                        );
                        self.io = interface
                            .check_stage(
                                &mut self.resources,
                                &vs_ep,
                                vertex_stage,
                                core::mem::take(&mut self.io),
                                self.primitive_topology,
                            )
                            .map_err(vs_err)?;
                        self.validated |= wgt::ShaderStages::VERTEX;

                        self.io = interface
                            .check_stage(
                                &mut self.resources,
                                &fs_ep,
                                fragment_stage,
                                core::mem::take(&mut self.io),
                                self.primitive_topology,
                            )
                            .map_err(fs_err)?;
                        self.validated |= wgt::ShaderStages::FRAGMENT;

                        let hal_shader = hal::ShaderInput::Naga(hal::NagaShader {
                            module: shader.module.clone(),
                            info: shader.info.clone(),
                            debug_source: shader.debug_source.clone(),
                        });
                        let hal_desc = hal::ShaderModuleDescriptor {
                            label: hal_label(
                                Some(shader_module.label.as_str())
                                    .filter(|label| !label.is_empty()),
                                self.device.instance_flags,
                            ),
                            runtime_checks,
                        };
                        let raw = unsafe {
                            self.device
                                .raw()
                                .create_shader_module(&hal_desc, hal_shader)
                        }
                        .map_err(|error| match error {
                            hal::ShaderError::Device(error) => {
                                CreatePipelineError::Device(self.device.handle_hal_error(error))
                            }
                            hal::ShaderError::Compilation(message) => {
                                CreatePipelineError::Internal {
                                    stage: wgt::ShaderStages::VERTEX | wgt::ShaderStages::FRAGMENT,
                                    message,
                                }
                            }
                        })?;

                        let shared_module = Arc::new(GeneratedModule {
                            device: self.device,
                            raw: ManuallyDrop::new(raw),
                        });
                        return Ok((
                            CompiledStage {
                                module: StageModule::Generated(Arc::clone(&shared_module)),
                                entry_point: vs_ep,
                                constants: Cow::Owned(Default::default()),
                                zero_initialize_workgroup_memory: vertex_desc
                                    .zero_initialize_workgroup_memory,
                            },
                            CompiledStage {
                                module: StageModule::Generated(shared_module),
                                entry_point: fs_ep,
                                constants: Cow::Owned(Default::default()),
                                zero_initialize_workgroup_memory: fragment_desc
                                    .zero_initialize_workgroup_memory,
                            },
                        ));
                    }
                }
            }
        }

        let vs = self.compile(vertex_desc, vertex_stage)?;
        let fs = self.compile(fragment_desc, fragment_stage)?;
        Ok((vs, fs))
    }
}

impl CompiledStage<'_> {
    pub fn to_hal(&self) -> hal::ProgrammableStage<'_, dyn hal::DynShaderModule> {
        let module = match self.module {
            StageModule::Generated(ref generated) => &**generated.raw,
            StageModule::Passthrough(raw) => raw,
        };
        hal::ProgrammableStage {
            module,
            entry_point: &self.entry_point,
            constants: &self.constants,
            zero_initialize_workgroup_memory: self.zero_initialize_workgroup_memory,
        }
    }
}
