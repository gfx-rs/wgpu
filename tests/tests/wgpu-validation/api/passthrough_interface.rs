//! Tests for validating pipelines that use passthrough shaders with an interface description.
//!
//! Each scenario runs once with a WGSL module and once with a passthrough module whose
//! description is derived from the same WGSL, and both must give the same result.

use std::{borrow::Cow, collections::HashMap, ops::Range};

use wgpu::*;

const BUFFER_SHADER: &str = "
    struct Data { a: array<vec4<u32>, 4> }

    @group(0) @binding(0) var<storage, read_write> data: Data;
    @group(0) @binding(1) var<uniform> params: vec4<u32>;

    @compute @workgroup_size(8, 4, 1)
    fn main() {
        data.a[0] = params;
    }
";

const TEXTURE_SHADER: &str = "
    @group(0) @binding(0) var tex: texture_2d<f32>;
    @group(0) @binding(1) var samp: sampler;
    @group(0) @binding(2) var out: texture_storage_2d<rgba8unorm, write>;

    @compute @workgroup_size(1)
    fn main() {
        textureStore(out, vec2(0), textureSampleLevel(tex, samp, vec2(0.0), 0.0));
    }
";

const WORKGROUP_SIZE_SHADER: &str = "
    @compute @workgroup_size(512)
    fn main() {}
";

const WORKGROUP_MEMORY_SHADER: &str = "
    var<workgroup> scratch: array<u32, 8192>;

    @compute @workgroup_size(1)
    fn main() {
        scratch[0] = 1u;
    }
";

const IMMEDIATE_SHADER: &str = "
    struct Immediates {
        a: f32,
        b: vec4<f32>,
    }
    var<immediate> im: Immediates;

    @group(0) @binding(0) var<storage, read_write> output: vec4<f32>;

    @compute @workgroup_size(1)
    fn main() {
        output = im.b * im.a;
    }
";

#[derive(Clone, Copy, Debug)]
enum Source {
    Wgsl,
    Passthrough,
}

fn device(limits: Limits) -> (Device, Queue) {
    Device::noop(&DeviceDescriptor {
        required_features: Features::PASSTHROUGH_SHADERS
            | Features::DUAL_SOURCE_BLENDING
            | Features::CLIP_DISTANCES
            | Features::IMMEDIATES
            | Features::SHADER_BARYCENTRICS,
        required_limits: limits,
        ..Default::default()
    })
}

fn binding_type(module: &naga::Module, var: &naga::GlobalVariable) -> BindingType {
    let view_dimension = |dim, arrayed| match (dim, arrayed) {
        (naga::ImageDimension::D1, _) => TextureViewDimension::D1,
        (naga::ImageDimension::D2, false) => TextureViewDimension::D2,
        (naga::ImageDimension::D2, true) => TextureViewDimension::D2Array,
        (naga::ImageDimension::D3, _) => TextureViewDimension::D3,
        (naga::ImageDimension::Cube, false) => TextureViewDimension::Cube,
        (naga::ImageDimension::Cube, true) => TextureViewDimension::CubeArray,
    };
    match module.types[var.ty].inner {
        naga::TypeInner::Image {
            dim,
            arrayed,
            class,
        } => match class {
            naga::ImageClass::Sampled { kind, multi } => BindingType::Texture {
                sample_type: match kind {
                    naga::ScalarKind::Float => TextureSampleType::Float { filterable: true },
                    naga::ScalarKind::Sint => TextureSampleType::Sint,
                    naga::ScalarKind::Uint => TextureSampleType::Uint,
                    _ => unreachable!(),
                },
                view_dimension: view_dimension(dim, arrayed),
                multisampled: multi,
            },
            naga::ImageClass::Depth { multi } => BindingType::Texture {
                sample_type: TextureSampleType::Depth,
                view_dimension: view_dimension(dim, arrayed),
                multisampled: multi,
            },
            naga::ImageClass::Storage { format, access } => BindingType::StorageTexture {
                access: if access.contains(naga::StorageAccess::ATOMIC) {
                    StorageTextureAccess::Atomic
                } else if access == naga::StorageAccess::LOAD {
                    StorageTextureAccess::ReadOnly
                } else if access == naga::StorageAccess::STORE {
                    StorageTextureAccess::WriteOnly
                } else {
                    StorageTextureAccess::ReadWrite
                },
                format: wgpu_core::validation::map_storage_format_from_naga(format),
                view_dimension: view_dimension(dim, arrayed),
            },
            naga::ImageClass::External => BindingType::ExternalTexture,
        },
        naga::TypeInner::Sampler { comparison } => BindingType::Sampler(if comparison {
            SamplerBindingType::Comparison
        } else {
            SamplerBindingType::Filtering
        }),
        naga::TypeInner::AccelerationStructure { vertex_return } => {
            BindingType::AccelerationStructure { vertex_return }
        }
        ref ty => BindingType::Buffer {
            ty: match var.space {
                naga::AddressSpace::Uniform => BufferBindingType::Uniform,
                naga::AddressSpace::Storage { access } => BufferBindingType::Storage {
                    read_only: !access.contains(naga::StorageAccess::STORE),
                },
                _ => unreachable!(),
            },
            has_dynamic_offset: false,
            min_binding_size: BufferSize::new(ty.size(module.to_ctx()).into()),
        },
    }
}

/// Add the byte ranges of `ty` at `offset` that are not padding to `ranges`, as Naga finds them.
fn immediate_ranges(
    module: &naga::Module,
    ty: naga::Handle<naga::Type>,
    offset: u32,
    ranges: &mut Vec<Range<u32>>,
) {
    match module.types[ty].inner {
        naga::TypeInner::Struct { ref members, .. } => {
            for member in members {
                immediate_ranges(module, member.ty, offset + member.offset, ranges);
            }
        }
        naga::TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            let stride = module.types[ty].inner.size(module.to_ctx()) / columns as u32;
            for column in 0..columns as u32 {
                let start = offset + column * stride;
                ranges.push(start..start + rows as u32 * u32::from(scalar.width));
            }
        }
        ref other => ranges.push(offset..offset + other.size(module.to_ctx())),
    }
}

/// Add the stage inputs or outputs described by `binding` and `ty` to `list`.
fn varyings(
    module: &naga::Module,
    binding: Option<&naga::Binding>,
    ty: naga::Handle<naga::Type>,
    list: &mut Vec<PassthroughVarying>,
    clip_distance_count: &mut u32,
) {
    let (scalar, components) = match module.types[ty].inner {
        naga::TypeInner::Struct { ref members, .. } => {
            for member in members {
                varyings(
                    module,
                    member.binding.as_ref(),
                    member.ty,
                    list,
                    clip_distance_count,
                );
            }
            return;
        }
        naga::TypeInner::Array {
            size: naga::ArraySize::Constant(size),
            ..
        } => {
            assert_eq!(
                binding,
                Some(&naga::Binding::BuiltIn(BuiltIn::ClipDistances))
            );
            *clip_distance_count = size.get();
            list.push(PassthroughVarying::BuiltIn(BuiltIn::ClipDistances));
            return;
        }
        naga::TypeInner::Scalar(scalar) => (scalar, 1),
        naga::TypeInner::Vector { size, scalar } => (scalar, size as u8),
        ref other => panic!("unexpected varying type {other:?}"),
    };
    list.push(match *binding.unwrap() {
        naga::Binding::BuiltIn(built_in) => PassthroughVarying::BuiltIn(built_in),
        naga::Binding::Location {
            location,
            interpolation,
            sampling,
            per_primitive,
            blend_src,
        } => PassthroughVarying::UserDefined {
            location,
            ty: PassthroughVaryingType {
                scalar: match scalar {
                    naga::Scalar::F16 => PassthroughScalarType::F16,
                    naga::Scalar::F32 => PassthroughScalarType::F32,
                    naga::Scalar::F64 => PassthroughScalarType::F64,
                    naga::Scalar::I32 => PassthroughScalarType::I32,
                    naga::Scalar::U32 => PassthroughScalarType::U32,
                    other => panic!("unexpected varying scalar {other:?}"),
                },
                components,
            },
            interpolation,
            sampling,
            per_primitive,
            blend_src,
        },
    });
}

/// Describe the entry points of `source`, the way a shader compiler's reflection would.
fn describe(source: &str) -> Vec<PassthroughShaderEntryPoint<'static>> {
    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();

    let mut entry_points = Vec::new();
    for (index, entry_point) in module.entry_points.iter().enumerate() {
        let function_info = info.get_entry_point(index);
        let mut bindings = Vec::new();
        let mut binding_of = HashMap::new();
        let mut total_workgroup_memory = 0;
        let mut immediate_data_size = 0;
        let mut immediate_data_ranges = Vec::new();
        for (handle, var) in module.global_variables.iter() {
            if function_info[handle].is_empty() {
                continue;
            }
            if var.space == naga::AddressSpace::WorkGroup {
                total_workgroup_memory += module.types[var.ty]
                    .inner
                    .size(module.to_ctx())
                    .next_multiple_of(16);
            }
            if var.space == naga::AddressSpace::Immediate {
                immediate_data_size = module.types[var.ty].inner.size(module.to_ctx());
                immediate_ranges(&module, var.ty, 0, &mut immediate_data_ranges);
            }
            if let Some(binding) = var.binding {
                binding_of.insert(handle, binding);
                bindings.push(PassthroughBinding {
                    binding,
                    ty: binding_type(&module, var),
                });
            }
        }
        let texture_sampler_pairs = function_info
            .sampling_set
            .iter()
            .map(|key| (binding_of[&key.image], binding_of[&key.sampler]))
            .collect::<Vec<_>>();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut clip_distance_count = 0;
        for argument in entry_point.function.arguments.iter() {
            varyings(
                &module,
                argument.binding.as_ref(),
                argument.ty,
                &mut inputs,
                &mut clip_distance_count,
            );
        }
        if let Some(ref result) = entry_point.function.result {
            varyings(
                &module,
                result.binding.as_ref(),
                result.ty,
                &mut outputs,
                &mut clip_distance_count,
            );
        }
        let [x, y, z] = entry_point.workgroup_size;
        entry_points.push(PassthroughShaderEntryPoint {
            name: entry_point.name.clone().into(),
            workgroup_size: (x, y, z),
            clip_distance_count,
            texture_sampler_pairs: texture_sampler_pairs.into(),
            interface: Some(PassthroughEntryPointInterfaceInfo {
                bindings: bindings.into(),
                total_workgroup_memory,
                immediate_data_size,
                immediate_data_ranges: immediate_data_ranges.into(),
                stage: entry_point.stage,
                inputs: inputs.into(),
                outputs: outputs.into(),
                used_features: Features::empty(),
            }),
            ..Default::default()
        });
    }
    entry_points
}

/// The layout wgpu derives for a pipeline using all of `entry_points`, or `None` if none of them
/// are described.
fn layout_from_description(
    entry_points: &[PassthroughShaderEntryPoint<'_>],
) -> Option<PassthroughPipelineLayout<'static>> {
    let mut groups: Vec<Vec<BindGroupLayoutEntry>> = Vec::new();
    let mut immediate_size = 0;
    let mut described = false;
    for entry_point in entry_points {
        let Some(ref interface) = entry_point.interface else {
            continue;
        };
        described = true;
        let visibility = match interface.stage {
            ShaderStage::Vertex => ShaderStages::VERTEX,
            ShaderStage::Fragment => ShaderStages::FRAGMENT,
            ShaderStage::Compute => ShaderStages::COMPUTE,
            _ => ShaderStages::empty(),
        };
        immediate_size = immediate_size.max(interface.immediate_data_size);
        for binding in interface.bindings.iter() {
            let ty = match binding.ty {
                BindingType::Texture {
                    sample_type: TextureSampleType::Float { .. },
                    view_dimension,
                    multisampled,
                } => BindingType::Texture {
                    sample_type: TextureSampleType::Float {
                        filterable: entry_point
                            .texture_sampler_pairs
                            .iter()
                            .any(|&(texture, _)| texture == binding.binding),
                    },
                    view_dimension,
                    multisampled,
                },
                BindingType::Sampler(SamplerBindingType::Comparison) => {
                    BindingType::Sampler(SamplerBindingType::Comparison)
                }
                BindingType::Sampler(_) => BindingType::Sampler(SamplerBindingType::Filtering),
                ty => ty,
            };
            let group = binding.binding.group as usize;
            if groups.len() <= group {
                groups.resize(group + 1, Vec::new());
            }
            match groups[group]
                .iter_mut()
                .find(|entry| entry.binding == binding.binding.binding)
            {
                Some(entry) => entry.visibility |= visibility,
                None => groups[group].push(BindGroupLayoutEntry {
                    binding: binding.binding.binding,
                    visibility,
                    ty,
                    count: None,
                }),
            }
        }
    }
    described.then(|| PassthroughPipelineLayout {
        bind_group_layouts: groups.into_iter().map(Cow::Owned).collect(),
        immediate_size,
    })
}

fn passthrough_module(
    device: &Device,
    entry_points: Vec<PassthroughShaderEntryPoint<'static>>,
) -> ShaderModule {
    let layout = layout_from_description(&entry_points);
    passthrough_module_with_layout(device, entry_points, layout)
}

fn passthrough_module_with_layout(
    device: &Device,
    entry_points: Vec<PassthroughShaderEntryPoint<'static>>,
    layout: Option<PassthroughPipelineLayout<'static>>,
) -> ShaderModule {
    // SAFETY: The noop backend never runs the shader.
    unsafe {
        device.create_shader_module_passthrough(ShaderModuleDescriptorPassthrough {
            entry_points: entry_points.into(),
            layout,
            spirv: Some(Cow::Borrowed(&[0x0723_0203])),
            ..Default::default()
        })
    }
}

/// A [`PassthroughPipelineLayout`] with one bind group.
fn one_group_layout(
    entries: &[BindGroupLayoutEntry],
    immediate_size: u32,
) -> PassthroughPipelineLayout<'static> {
    PassthroughPipelineLayout {
        bind_group_layouts: vec![Cow::Owned(entries.to_vec())].into(),
        immediate_size,
    }
}

/// Create a WGSL module from `wgsl`, or a passthrough module described from it. The passthrough
/// module is compiled for `layout`, or for the layout wgpu derives if that is `None`.
fn module(
    device: &Device,
    source: Source,
    wgsl: &str,
    layout: Option<&PassthroughPipelineLayout<'static>>,
) -> ShaderModule {
    match source {
        Source::Wgsl => device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(wgsl.into()),
        }),
        Source::Passthrough => {
            let entry_points = describe(wgsl);
            let layout = layout
                .cloned()
                .or_else(|| layout_from_description(&entry_points));
            passthrough_module_with_layout(device, entry_points, layout)
        }
    }
}

fn compute_pipeline(
    device: &Device,
    module: &ShaderModule,
    layout: Option<&PipelineLayout>,
) -> ComputePipeline {
    device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout,
        module,
        entry_point: None,
        compilation_options: Default::default(),
        cache: None,
    })
}

fn buffer(device: &Device, size: u64, usage: BufferUsages) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: None,
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn dispatch(device: &Device, pipeline: &ComputePipeline, bind_group: &BindGroup) {
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.finish();
}

/// Run `scenario` with a WGSL module and with a described passthrough module, check that both
/// give the same first validation error, and return it.
///
/// The passthrough module is compiled for the layout wgpu derives.
fn run(wgsl: &str, scenario: impl Fn(&Device, &ShaderModule)) -> Option<String> {
    run_with_limits(Limits::default(), wgsl, None, scenario)
}

/// Like [`run`], with the passthrough module compiled for `layout` if it is `Some`.
fn run_with_limits(
    limits: Limits,
    wgsl: &str,
    layout: Option<PassthroughPipelineLayout<'static>>,
    scenario: impl Fn(&Device, &ShaderModule),
) -> Option<String> {
    let mut outcomes = [Source::Wgsl, Source::Passthrough].map(|source| {
        let (device, _queue) = device(limits.clone());
        let module = module(&device, source, wgsl, layout.as_ref());
        let scope = device.push_error_scope(ErrorFilter::Validation);
        scenario(&device, &module);
        pollster::block_on(scope.pop()).map(|error| error.to_string())
    });
    let [wgsl_outcome, passthrough_outcome] = &mut outcomes;
    assert_eq!(wgsl_outcome, passthrough_outcome);
    wgsl_outcome.take()
}

fn assert_valid(outcome: Option<String>) {
    if let Some(error) = outcome {
        panic!("unexpected validation error: {error}");
    }
}

fn assert_error(outcome: Option<String>, expected: &str) {
    let error = outcome.expect("expected a validation error");
    assert!(
        error.to_lowercase().contains(&expected.to_lowercase()),
        "expected an error containing {expected:?}, got:\n{error}"
    );
}

fn explicit_buffer_case(
    data_ty: BufferBindingType,
    data_min_size: Option<u64>,
    data_visibility: ShaderStages,
    data_size: u64,
) -> Option<String> {
    let entries = [
        BindGroupLayoutEntry {
            binding: 0,
            visibility: data_visibility,
            ty: BindingType::Buffer {
                ty: data_ty,
                has_dynamic_offset: false,
                min_binding_size: data_min_size.and_then(BufferSize::new),
            },
            count: None,
        },
        BindGroupLayoutEntry {
            binding: 1,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: BufferSize::new(16),
            },
            count: None,
        },
    ];
    let layout = one_group_layout(&entries, 0);
    run_with_limits(
        Limits::default(),
        BUFFER_SHADER,
        Some(layout),
        |device, module| {
            let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
            let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipeline = compute_pipeline(device, module, Some(&layout));
            let data_usage = match data_ty {
                BufferBindingType::Uniform => BufferUsages::UNIFORM,
                BufferBindingType::Storage { .. } => BufferUsages::STORAGE,
            };
            let data = buffer(device, data_size, data_usage);
            let params = buffer(device, 16, BufferUsages::UNIFORM);
            let bind_group = device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &bgl,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: data.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                ],
            });
            dispatch(device, &pipeline, &bind_group);
        },
    )
}

const STORAGE_RW: BufferBindingType = BufferBindingType::Storage { read_only: false };

#[test]
fn explicit_layout_valid() {
    assert_valid(explicit_buffer_case(
        STORAGE_RW,
        Some(64),
        ShaderStages::COMPUTE,
        64,
    ));
}

#[test]
fn explicit_layout_wrong_buffer_type() {
    assert_error(
        explicit_buffer_case(
            BufferBindingType::Storage { read_only: true },
            Some(64),
            ShaderStages::COMPUTE,
            64,
        ),
        "doesn't match the shader",
    );
    assert_error(
        explicit_buffer_case(
            BufferBindingType::Uniform,
            Some(64),
            ShaderStages::COMPUTE,
            64,
        ),
        "doesn't match the shader",
    );
}

#[test]
fn explicit_layout_invisible() {
    assert_error(
        explicit_buffer_case(STORAGE_RW, Some(64), ShaderStages::FRAGMENT, 64),
        "Visibility flags don't include the shader stage",
    );
}

#[test]
fn explicit_layout_min_binding_size_too_small() {
    assert_error(
        explicit_buffer_case(STORAGE_RW, Some(32), ShaderStages::COMPUTE, 64),
        "Buffer structure size 64",
    );
}

#[test]
fn late_sized_buffer() {
    assert_valid(explicit_buffer_case(
        STORAGE_RW,
        None,
        ShaderStages::COMPUTE,
        64,
    ));
    assert_error(
        explicit_buffer_case(STORAGE_RW, None, ShaderStages::COMPUTE, 32),
        "is bound with size 32 where the shader expects 64",
    );
}

fn derived_buffer_bind_group(
    device: &Device,
    pipeline: &ComputePipeline,
    data_size: u64,
) -> BindGroup {
    let data = buffer(device, data_size, BufferUsages::STORAGE);
    let params = buffer(device, 16, BufferUsages::UNIFORM);
    device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: data.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: params.as_entire_binding(),
            },
        ],
    })
}

#[test]
fn derived_layout() {
    assert_valid(run(BUFFER_SHADER, |device, module| {
        let pipeline = compute_pipeline(device, module, None);
        let bind_group = derived_buffer_bind_group(device, &pipeline, 64);
        dispatch(device, &pipeline, &bind_group);
    }));
}

#[test]
fn derived_layout_min_binding_size() {
    assert_error(
        run(BUFFER_SHADER, |device, module| {
            let pipeline = compute_pipeline(device, module, None);
            derived_buffer_bind_group(device, &pipeline, 32);
        }),
        "is less than minimum 64",
    );
}

#[test]
fn derived_layout_is_exclusive_to_its_pipeline() {
    assert_error(
        run(BUFFER_SHADER, |device, module| {
            let pipeline_a = compute_pipeline(device, module, None);
            let pipeline_b = compute_pipeline(device, module, None);
            let bind_group = derived_buffer_bind_group(device, &pipeline_a, 64);
            dispatch(device, &pipeline_b, &bind_group);
        }),
        "Exclusive pipelines don't match",
    );
}

#[test]
fn workgroup_size_limit() {
    assert_error(
        run(WORKGROUP_SIZE_SHADER, |device, module| {
            compute_pipeline(device, module, None);
        }),
        "max_compute_invocations_per_workgroup",
    );
}

#[test]
fn workgroup_memory_limit() {
    assert_error(
        run(WORKGROUP_MEMORY_SHADER, |device, module| {
            compute_pipeline(device, module, None);
        }),
        "max_compute_workgroup_storage_size",
    );
}

fn texture_bind_group(
    device: &Device,
    layout: &BindGroupLayout,
    sampled_format: TextureFormat,
) -> BindGroup {
    let texture = |format, usage| {
        device
            .create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default())
    };
    let sampled = texture(sampled_format, TextureUsages::TEXTURE_BINDING);
    let storage = texture(TextureFormat::Rgba8Unorm, TextureUsages::STORAGE_BINDING);
    let sampler = device.create_sampler(&SamplerDescriptor {
        min_filter: FilterMode::Linear,
        ..Default::default()
    });
    device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(&sampled),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::Sampler(&sampler),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(&storage),
            },
        ],
    })
}

#[test]
fn derived_layout_textures() {
    assert_valid(run(TEXTURE_SHADER, |device, module| {
        let pipeline = compute_pipeline(device, module, None);
        let bind_group = texture_bind_group(
            device,
            &pipeline.get_bind_group_layout(0),
            TextureFormat::Rgba8Unorm,
        );
        dispatch(device, &pipeline, &bind_group);
    }));
}

#[test]
fn derived_layout_sampled_texture_is_filterable() {
    assert_error(
        run(TEXTURE_SHADER, |device, module| {
            let pipeline = compute_pipeline(device, module, None);
            texture_bind_group(
                device,
                &pipeline.get_bind_group_layout(0),
                TextureFormat::R32Float,
            );
        }),
        "sample type",
    );
}

fn explicit_texture_case(filterable: bool, storage_format: TextureFormat) -> Option<String> {
    let entries = [
        BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        BindGroupLayoutEntry {
            binding: 1,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Sampler(SamplerBindingType::Filtering),
            count: None,
        },
        BindGroupLayoutEntry {
            binding: 2,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::StorageTexture {
                access: StorageTextureAccess::WriteOnly,
                format: storage_format,
                view_dimension: TextureViewDimension::D2,
            },
            count: None,
        },
    ];
    let layout = one_group_layout(&entries, 0);
    run_with_limits(
        Limits::default(),
        TEXTURE_SHADER,
        Some(layout),
        |device, module| {
            let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
            let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            compute_pipeline(device, module, Some(&layout));
        },
    )
}

#[test]
fn explicit_layout_textures() {
    assert_valid(explicit_texture_case(true, TextureFormat::Rgba8Unorm));
    assert_error(
        explicit_texture_case(false, TextureFormat::Rgba8Unorm),
        "non-filterable float texture",
    );
    assert_error(
        explicit_texture_case(true, TextureFormat::Rgba8Uint),
        "Texture class",
    );
}

fn described_buffer(min_binding_size: Option<u64>) -> PassthroughShaderEntryPoint<'static> {
    PassthroughShaderEntryPoint {
        name: "main".into(),
        workgroup_size: (1, 1, 1),
        interface: Some(PassthroughEntryPointInterfaceInfo {
            bindings: vec![PassthroughBinding {
                binding: ResourceBinding {
                    group: 0,
                    binding: 0,
                },
                ty: BindingType::Buffer {
                    ty: STORAGE_RW,
                    has_dynamic_offset: false,
                    min_binding_size: min_binding_size.and_then(BufferSize::new),
                },
            }]
            .into(),
            ..empty_interface(ShaderStage::Compute)
        }),
        ..Default::default()
    }
}

#[test]
fn description_requires_buffer_min_binding_size() {
    let (device, _queue) = device(Limits::default());
    wgpu_test::fail(
        &device,
        || passthrough_module(&device, vec![described_buffer(None)]),
        Some("invalid interface description"),
    );
    wgpu_test::valid(&device, || {
        passthrough_module(&device, vec![described_buffer(Some(4))])
    });
}

#[test]
fn description_rejects_bad_sampling_pairs() {
    let (device, _queue) = device(Limits::default());
    let resource = |binding| ResourceBinding { group: 0, binding };
    let mut entry_point = described_buffer(Some(4));
    let pairs = [
        // Not in the bindings.
        (resource(1), resource(2)),
        // A buffer instead of a texture and a sampler.
        (resource(0), resource(0)),
    ];
    for pair in pairs {
        entry_point.texture_sampler_pairs = vec![pair].into();
        wgpu_test::fail(
            &device,
            || passthrough_module(&device, vec![entry_point.clone()]),
            Some("invalid interface description"),
        );
    }
}

#[test]
fn undescribed_entry_point_cannot_derive_layout() {
    let (device, _queue) = device(Limits::default());
    let mut entry_point = described_buffer(None);
    entry_point.interface = None;
    let module = passthrough_module(&device, vec![entry_point]);
    wgpu_test::fail(
        &device,
        || compute_pipeline(&device, &module, None),
        Some("passthrough"),
    );
}

#[test]
fn described_entry_point_needs_matching_stage() {
    let (device, _queue) = device(Limits::default());
    let module = passthrough_module(&device, vec![described_buffer(Some(4))]);
    wgpu_test::fail(
        &device,
        || {
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: VertexState {
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: Some(DepthStencilState {
                    format: TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: None,
                multiview_mask: None,
                cache: None,
            })
        },
        Some("Unable to find entry point `main` for stage `Vertex`"),
    );
}

const ONE_PER_STAGE_SHADER: &str = "
    @vertex
    fn vs() -> @builtin(position) vec4<f32> {
        return vec4(0.0);
    }

    @fragment
    fn fs() -> @location(0) vec4<f32> {
        return vec4(1.0);
    }
";

fn render_pipeline(
    device: &Device,
    layout: Option<&PipelineLayout>,
    (vertex, vs): (&ShaderModule, Option<&str>),
    (fragment, fs): (&ShaderModule, Option<&str>),
) {
    let _ = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout,
        vertex: VertexState {
            module: vertex,
            entry_point: vs,
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(FragmentState {
            module: fragment,
            entry_point: fs,
            compilation_options: Default::default(),
            targets: &[Some(TextureFormat::Rgba8Unorm.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
}

#[test]
fn omitted_entry_point_is_chosen_by_stage() {
    assert_valid(run(ONE_PER_STAGE_SHADER, |device, module| {
        render_pipeline(device, None, (module, None), (module, None));
    }));
    assert_error(
        run(ONE_PER_STAGE_SHADER, |device, module| {
            let _ = compute_pipeline(device, module, None);
        }),
        "No entry point found for stage `Compute`",
    );
}

const RENDER_SHADER: &str = "
    enable dual_source_blending;
    enable clip_distances;

    struct VertexOutput {
        @builtin(position) position: vec4<f32>,
        @location(0) color: vec4<f32>,
        @location(1) @interpolate(flat) id: u32,
    }

    @vertex
    fn vs(@location(0) pos: vec2<f32>, @builtin(vertex_index) index: u32) -> VertexOutput {
        return VertexOutput(vec4(pos, 0.0, 1.0), vec4(1.0), index);
    }

    struct ClipOutput {
        @builtin(position) position: vec4<f32>,
        @builtin(clip_distances) clip: array<f32, 8>,
        @location(14) value: f32,
    }

    @vertex
    fn vs_clip() -> ClipOutput {
        var out: ClipOutput;
        return out;
    }

    @fragment
    fn fs(in: VertexOutput) -> @location(0) vec4<f32> {
        return in.color;
    }

    @fragment
    fn fs_wrong_input(@location(1) @interpolate(flat) id: i32) -> @location(0) vec4<f32> {
        return vec4(f32(id));
    }

    @fragment
    fn fs_wrong_interpolation(@location(0) @interpolate(linear) color: vec4<f32>) -> @location(0) vec4<f32> {
        return color;
    }

    struct DepthOutput {
        @location(0) color: vec4<f32>,
        @builtin(frag_depth) depth: f32,
    }

    @fragment
    fn fs_depth() -> DepthOutput {
        return DepthOutput(vec4(1.0), 0.5);
    }

    struct ColorOutput {
        @builtin(position) position: vec4<f32>,
        @location(0) color: vec4<f32>,
    }

    @vertex
    fn vs_color() -> ColorOutput {
        return ColorOutput(vec4(0.0), vec4(1.0));
    }

    @fragment
    fn fs_built_ins(
        @builtin(front_facing) front_facing: bool,
        @builtin(sample_mask) sample_mask: u32,
        @location(0) color: vec4<f32>,
    ) -> @location(0) vec4<f32> {
        return color;
    }

    struct DualOutput {
        @location(0) @blend_src(0) color: vec4<f32>,
        @location(0) @blend_src(1) blend: vec4<f32>,
    }

    @fragment
    fn fs_dual() -> DualOutput {
        return DualOutput(vec4(1.0), vec4(0.5));
    }
";

const DUAL_SOURCE_BLEND: BlendState = BlendState {
    color: BlendComponent {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::Src1,
        operation: BlendOperation::Add,
    },
    alpha: BlendComponent::REPLACE,
};

struct RenderCase {
    vs: &'static str,
    fs: &'static str,
    vertex_format: Option<VertexFormat>,
    target_format: TextureFormat,
    blend: Option<BlendState>,
}

impl Default for RenderCase {
    fn default() -> Self {
        Self {
            vs: "vs",
            fs: "fs",
            vertex_format: Some(VertexFormat::Float32x2),
            target_format: TextureFormat::Rgba8Unorm,
            blend: None,
        }
    }
}

fn render_case(case: RenderCase) -> Option<String> {
    render_case_with_limits(Limits::default(), case)
}

fn render_case_with_limits(limits: Limits, case: RenderCase) -> Option<String> {
    run_with_limits(limits, RENDER_SHADER, None, |device, module| {
        let attributes = case
            .vertex_format
            .map(|format| VertexAttribute {
                format,
                offset: 0,
                shader_location: 0,
            })
            .into_iter()
            .collect::<Vec<_>>();
        let buffers = [Some(VertexBufferLayout {
            array_stride: 16,
            step_mode: VertexStepMode::Vertex,
            attributes: &attributes,
        })];
        let _ = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: VertexState {
                module,
                entry_point: Some(case.vs),
                compilation_options: Default::default(),
                buffers: if attributes.is_empty() { &[] } else { &buffers },
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(FragmentState {
                module,
                entry_point: Some(case.fs),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: case.target_format,
                    blend: case.blend,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
    })
}

#[test]
fn render_valid() {
    assert_valid(render_case(RenderCase::default()));
}

#[test]
fn render_vertex_attribute() {
    assert_error(
        render_case(RenderCase {
            vertex_format: Some(VertexFormat::Uint32x2),
            ..Default::default()
        }),
        "location[0]",
    );
    assert_error(
        render_case(RenderCase {
            vertex_format: None,
            ..Default::default()
        }),
        "location[0]",
    );
}

#[test]
fn render_inter_stage_mismatch() {
    assert_error(
        render_case(RenderCase {
            fs: "fs_wrong_input",
            ..Default::default()
        }),
        "location[1]",
    );
    assert_error(
        render_case(RenderCase {
            fs: "fs_wrong_interpolation",
            ..Default::default()
        }),
        "interpolation",
    );
}

#[test]
fn render_color_target_format() {
    assert_error(
        render_case(RenderCase {
            target_format: TextureFormat::Rgba8Uint,
            ..Default::default()
        }),
        "output",
    );
}

#[test]
fn render_frag_depth_needs_depth_attachment() {
    assert_error(
        render_case(RenderCase {
            fs: "fs_depth",
            ..Default::default()
        }),
        "depth",
    );
}

#[test]
fn render_dual_source_blending() {
    assert_valid(render_case(RenderCase {
        fs: "fs_dual",
        blend: Some(DUAL_SOURCE_BLEND),
        ..Default::default()
    }));
    assert_error(
        render_case(RenderCase {
            blend: Some(DUAL_SOURCE_BLEND),
            ..Default::default()
        }),
        "dual-source",
    );
}

#[test]
fn render_clip_distances_reduce_output_locations() {
    assert_error(
        render_case(RenderCase {
            vs: "vs_clip",
            fs: "fs_depth",
            vertex_format: None,
            ..Default::default()
        }),
        "location",
    );
}

/// Run `IMMEDIATE_SHADER` with a layout of `layout_size` bytes of immediate data, or a derived
/// layout, setting immediate data for `ranges` before dispatching.
fn immediates_case(layout_size: Option<u32>, ranges: &[Range<u32>]) -> Option<String> {
    let limits = Limits {
        max_immediate_size: 64,
        ..Default::default()
    };
    let entries = [BindGroupLayoutEntry {
        binding: 0,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }];
    let module_layout = layout_size.map(|size| one_group_layout(&entries, size));
    run_with_limits(limits, IMMEDIATE_SHADER, module_layout, |device, module| {
        let layout = layout_size.map(|immediate_size| {
            let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
            device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bgl)],
                immediate_size,
            })
        });
        let pipeline = compute_pipeline(device, module, layout.as_ref());
        let output = buffer(device, 16, BufferUsages::STORAGE);
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[BindGroupEntry {
                binding: 0,
                resource: output.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            for range in ranges {
                pass.set_immediates(range.start, &vec![0; range.len()]);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.finish();
    })
}

#[test]
fn immediates_padding_need_not_be_set() {
    assert_valid(immediates_case(None, &[0..4, 16..32]));
    assert_valid(immediates_case(Some(32), &[0..4, 16..32]));
}

#[test]
fn immediates_must_be_set() {
    assert_error(
        immediates_case(None, &[0..4, 4..16]),
        "missing byte ranges: 16..32",
    );
}

#[test]
fn layout_immediate_size_too_small() {
    assert_error(
        immediates_case(Some(16), &[]),
        "immediate size (16) must be >= the required immediate size (32)",
    );
}

fn assert_rejected(interface: PassthroughEntryPointInterfaceInfo<'static>, expected: &str) {
    assert_entry_point_rejected(
        PassthroughShaderEntryPoint {
            name: "main".into(),
            interface: Some(interface),
            ..Default::default()
        },
        expected,
    );
}

fn assert_entry_point_rejected(entry_point: PassthroughShaderEntryPoint<'static>, expected: &str) {
    let (device, _queue) = device(Limits::default());
    wgpu_test::fail(
        &device,
        || passthrough_module(&device, vec![entry_point]),
        Some(expected),
    );
}

#[test]
fn description_rejects_bad_varyings() {
    let position = |invariant| PassthroughVarying::BuiltIn(BuiltIn::Position { invariant });
    let barycentric =
        |perspective| PassthroughVarying::BuiltIn(BuiltIn::Barycentric { perspective });
    let user_defined = |location, components, blend_src| PassthroughVarying::UserDefined {
        location,
        ty: PassthroughVaryingType {
            scalar: PassthroughScalarType::F32,
            components,
        },
        interpolation: Some(Interpolation::Perspective),
        sampling: Some(Sampling::Center),
        per_primitive: false,
        blend_src,
    };
    let vertex = |outputs: Vec<PassthroughVarying>| PassthroughEntryPointInterfaceInfo {
        outputs: outputs.into(),
        ..empty_interface(ShaderStage::Vertex)
    };
    let fragment = |inputs: Vec<PassthroughVarying>, outputs: Vec<PassthroughVarying>| {
        PassthroughEntryPointInterfaceInfo {
            inputs: inputs.into(),
            outputs: outputs.into(),
            ..empty_interface(ShaderStage::Fragment)
        }
    };

    assert_rejected(empty_interface(ShaderStage::Mesh), "cannot be described");
    assert_rejected(
        vertex(vec![position(false), position(true)]),
        "listed more than once",
    );
    assert_rejected(
        fragment(vec![barycentric(false), barycentric(true)], vec![]),
        "listed more than once",
    );
    assert_rejected(
        vertex(vec![user_defined(0, 4, None), user_defined(0, 4, None)]),
        "listed more than once",
    );
    assert_rejected(vertex(vec![user_defined(0, 5, None)]), "1 to 4");
    for (clip_distance_count, outputs) in [
        (9, vec![PassthroughVarying::BuiltIn(BuiltIn::ClipDistances)]),
        (0, vec![PassthroughVarying::BuiltIn(BuiltIn::ClipDistances)]),
        (2, vec![]),
    ] {
        assert_entry_point_rejected(
            PassthroughShaderEntryPoint {
                name: "main".into(),
                clip_distance_count,
                interface: Some(vertex(outputs)),
                ..Default::default()
            },
            "clip distance count",
        );
    }
    assert_rejected(
        fragment(
            vec![PassthroughVarying::BuiltIn(BuiltIn::VertexIndex)],
            vec![],
        ),
        "cannot be an input of a Fragment entry point",
    );
    for built_in in [BuiltIn::GlobalInvocationId, BuiltIn::CullDistance] {
        assert_rejected(
            vertex(vec![PassthroughVarying::BuiltIn(built_in)]),
            "cannot be an output of a Vertex entry point",
        );
    }
    assert_rejected(
        PassthroughEntryPointInterfaceInfo {
            outputs: vec![PassthroughVarying::BuiltIn(BuiltIn::LocalInvocationIndex)].into(),
            ..empty_interface(ShaderStage::Compute)
        },
        "cannot be an output of a Compute entry point",
    );
    let varying = |scalar, interpolation, sampling| PassthroughVarying::UserDefined {
        location: 0,
        ty: PassthroughVaryingType {
            scalar,
            components: 4,
        },
        interpolation,
        sampling,
        per_primitive: false,
        blend_src: None,
    };
    for output in [
        varying(PassthroughScalarType::F32, None, None),
        varying(
            PassthroughScalarType::U32,
            Some(Interpolation::Perspective),
            None,
        ),
        varying(
            PassthroughScalarType::F32,
            Some(Interpolation::Flat),
            Some(Sampling::Center),
        ),
        varying(
            PassthroughScalarType::F32,
            Some(Interpolation::Perspective),
            Some(Sampling::First),
        ),
    ] {
        assert_rejected(vertex(vec![output]), "interpolation or sampling");
    }
    for outputs in [
        vec![user_defined(0, 4, None), user_defined(0, 4, Some(0))],
        vec![user_defined(0, 4, Some(0)), user_defined(0, 4, Some(7))],
        vec![user_defined(0, 4, Some(0)), user_defined(0, 3, Some(1))],
        vec![
            user_defined(0, 4, Some(0)),
            user_defined(0, 4, Some(1)),
            user_defined(1, 4, None),
        ],
    ] {
        assert_rejected(fragment(vec![], outputs), "blend sources");
    }
    assert_rejected(
        vertex(vec![
            user_defined(0, 4, Some(0)),
            user_defined(0, 4, Some(1)),
        ]),
        "blend sources",
    );
}

#[test]
fn description_rejects_bad_immediate_data_ranges() {
    let (device, _queue) = device(Limits {
        max_immediate_size: 64,
        ..Default::default()
    });
    let module = |immediate_data_size, ranges: Vec<Range<u32>>| {
        let entry_point = PassthroughShaderEntryPoint {
            name: "main".into(),
            interface: Some(PassthroughEntryPointInterfaceInfo {
                immediate_data_size,
                immediate_data_ranges: ranges.into(),
                ..empty_interface(ShaderStage::Compute)
            }),
            ..Default::default()
        };
        passthrough_module(&device, vec![entry_point])
    };
    for ranges in [vec![0..4, 4..4], vec![0..4, 12..20]] {
        wgpu_test::fail(&device, || module(16, ranges), Some("immediate data range"));
    }
    wgpu_test::fail(&device, || module(68, vec![]), Some("exceeds the limit"));
    wgpu_test::fail(
        &device,
        || module(u32::MAX, vec![]),
        Some("exceeds the limit"),
    );
}

#[test]
fn description_rejects_external_textures() {
    assert_rejected(
        PassthroughEntryPointInterfaceInfo {
            bindings: vec![PassthroughBinding {
                binding: ResourceBinding {
                    group: 0,
                    binding: 0,
                },
                ty: BindingType::ExternalTexture,
            }]
            .into(),
            ..empty_interface(ShaderStage::Compute)
        },
        "external texture",
    );
}

#[test]
fn module_describes_all_entry_points_or_none() {
    let (device, _queue) = device(Limits::default());
    let undescribed = PassthroughShaderEntryPoint {
        name: "undescribed".into(),
        ..Default::default()
    };
    wgpu_test::fail(
        &device,
        || passthrough_module(&device, vec![described_buffer(Some(4)), undescribed]),
        Some("Describe all of a module's entry points or none"),
    );
}

#[test]
fn description_requires_used_features() {
    let (device, _queue) = Device::noop(&DeviceDescriptor {
        required_features: Features::PASSTHROUGH_SHADERS,
        ..Default::default()
    });
    let entry_point = PassthroughShaderEntryPoint {
        name: "main".into(),
        workgroup_size: (1, 1, 1),
        interface: Some(PassthroughEntryPointInterfaceInfo {
            used_features: Features::SHADER_F16,
            ..empty_interface(ShaderStage::Compute)
        }),
        ..Default::default()
    };
    wgpu_test::fail(
        &device,
        || passthrough_module(&device, vec![entry_point]),
        Some("SHADER_F16"),
    );
}

#[test]
fn description_implies_features() {
    let (device, _queue) = Device::noop(&DeviceDescriptor {
        required_features: Features::PASSTHROUGH_SHADERS,
        ..Default::default()
    });
    let f16_output = PassthroughVarying::UserDefined {
        location: 0,
        ty: PassthroughVaryingType {
            scalar: PassthroughScalarType::F16,
            components: 4,
        },
        interpolation: None,
        sampling: None,
        per_primitive: false,
        blend_src: None,
    };
    for (interface, feature) in [
        (
            PassthroughEntryPointInterfaceInfo {
                immediate_data_size: 16,
                ..empty_interface(ShaderStage::Compute)
            },
            "IMMEDIATES",
        ),
        (
            PassthroughEntryPointInterfaceInfo {
                outputs: vec![f16_output].into(),
                ..empty_interface(ShaderStage::Fragment)
            },
            "SHADER_F16",
        ),
        (
            PassthroughEntryPointInterfaceInfo {
                inputs: vec![PassthroughVarying::BuiltIn(BuiltIn::PrimitiveIndex)].into(),
                ..empty_interface(ShaderStage::Fragment)
            },
            "PRIMITIVE_INDEX",
        ),
        (
            PassthroughEntryPointInterfaceInfo {
                inputs: vec![PassthroughVarying::BuiltIn(BuiltIn::SubgroupSize)].into(),
                ..empty_interface(ShaderStage::Compute)
            },
            "SUBGROUP",
        ),
        (
            PassthroughEntryPointInterfaceInfo {
                inputs: vec![PassthroughVarying::UserDefined {
                    location: 0,
                    ty: PassthroughVaryingType {
                        scalar: PassthroughScalarType::F32,
                        components: 4,
                    },
                    interpolation: None,
                    sampling: None,
                    per_primitive: true,
                    blend_src: None,
                }]
                .into(),
                ..empty_interface(ShaderStage::Fragment)
            },
            "EXPERIMENTAL_MESH_SHADER",
        ),
    ] {
        let entry_point = PassthroughShaderEntryPoint {
            name: "main".into(),
            workgroup_size: (1, 1, 1),
            interface: Some(interface),
            ..Default::default()
        };
        wgpu_test::fail(
            &device,
            || passthrough_module(&device, vec![entry_point]),
            Some(feature),
        );
    }
}

fn empty_interface(stage: ShaderStage) -> PassthroughEntryPointInterfaceInfo<'static> {
    PassthroughEntryPointInterfaceInfo {
        stage,
        bindings: Cow::Borrowed(&[]),
        total_workgroup_memory: 0,
        immediate_data_size: 0,
        immediate_data_ranges: Cow::Borrowed(&[]),
        inputs: Cow::Borrowed(&[]),
        outputs: Cow::Borrowed(&[]),
        used_features: Features::empty(),
    }
}

fn storage_entry(binding: u32, min_binding_size: Option<u64>) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: STORAGE_RW,
            has_dynamic_offset: false,
            min_binding_size: min_binding_size.and_then(BufferSize::new),
        },
        count: None,
    }
}

/// Create a compute pipeline from a module described by `described_buffer(Some(4))` and compiled
/// for `module_layout`, with a pipeline layout of `pipeline_groups` and `immediate_size`.
fn layout_case(
    module_layout: PassthroughPipelineLayout<'static>,
    pipeline_groups: &[&[BindGroupLayoutEntry]],
    immediate_size: u32,
) -> Option<String> {
    let (device, _queue) = device(Limits {
        max_immediate_size: 64,
        ..Default::default()
    });
    let module = passthrough_module_with_layout(
        &device,
        vec![described_buffer(Some(4))],
        Some(module_layout),
    );
    let scope = device.push_error_scope(ErrorFilter::Validation);
    let bgls = pipeline_groups
        .iter()
        .map(|entries| {
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: None,
                entries,
            })
        })
        .collect::<Vec<_>>();
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &bgls.iter().map(Some).collect::<Vec<_>>(),
        immediate_size,
    });
    compute_pipeline(&device, &module, Some(&layout));
    pollster::block_on(scope.pop()).map(|error| error.to_string())
}

#[test]
fn described_module_requires_layout() {
    let (device, _queue) = device(Limits::default());
    wgpu_test::fail(
        &device,
        || passthrough_module_with_layout(&device, vec![described_buffer(Some(4))], None),
        Some("must give the pipeline layout"),
    );
}

#[test]
fn module_layout_rejects_duplicate_bindings() {
    let (device, _queue) = device(Limits::default());
    let entry = storage_entry(0, Some(4));
    wgpu_test::fail(
        &device,
        || {
            passthrough_module_with_layout(
                &device,
                vec![described_buffer(Some(4))],
                Some(one_group_layout(&[entry, entry], 0)),
            )
        },
        Some("layout is invalid"),
    );
}

#[test]
fn pipeline_layout_must_match_module_layout() {
    let entry = storage_entry(0, Some(4));
    let module_layout = || one_group_layout(&[entry], 0);
    assert_valid(layout_case(module_layout(), &[&[entry]], 0));

    let mismatches: [(&[&[BindGroupLayoutEntry]], u32); 5] = [
        // A different minimum binding size.
        (&[&[storage_entry(0, None)]], 0),
        // An extra binding.
        (&[&[entry, storage_entry(1, Some(4))]], 0),
        // Wider visibility.
        (
            &[&[BindGroupLayoutEntry {
                visibility: ShaderStages::COMPUTE | ShaderStages::FRAGMENT,
                ..entry
            }]],
            0,
        ),
        // Immediate data.
        (&[&[entry]], 16),
        // An extra bind group.
        (&[&[entry], &[storage_entry(0, Some(4))]], 0),
    ];
    for (groups, immediate_size) in mismatches {
        assert_error(
            layout_case(module_layout(), groups, immediate_size),
            "passthrough shader module was compiled for",
        );
    }
}

#[test]
fn module_layout_ignores_empty_groups() {
    let entry = storage_entry(0, Some(4));
    let module_layout = PassthroughPipelineLayout {
        bind_group_layouts: vec![Cow::Owned(vec![entry]), Cow::Owned(vec![])].into(),
        immediate_size: 0,
    };
    assert_valid(layout_case(module_layout, &[&[entry], &[]], 0));
    let module_layout = PassthroughPipelineLayout {
        bind_group_layouts: vec![Cow::Owned(vec![entry]), Cow::Owned(vec![])].into(),
        immediate_size: 0,
    };
    assert_valid(layout_case(module_layout, &[&[entry]], 0));
}

#[test]
fn derived_layout_must_match_module_layout() {
    let (device, _queue) = device(Limits::default());
    let entry = storage_entry(0, Some(4));
    let module = passthrough_module_with_layout(
        &device,
        vec![described_buffer(Some(4))],
        Some(one_group_layout(&[entry], 0)),
    );
    wgpu_test::valid(&device, || compute_pipeline(&device, &module, None));

    let module = passthrough_module_with_layout(
        &device,
        vec![described_buffer(Some(4))],
        Some(one_group_layout(&[storage_entry(0, Some(8))], 0)),
    );
    wgpu_test::fail(
        &device,
        || compute_pipeline(&device, &module, None),
        Some("not the layout"),
    );
}

#[test]
fn undescribed_module_layout_is_checked() {
    let (device, _queue) = device(Limits::default());
    let entry = storage_entry(0, Some(4));
    let mut entry_point = described_buffer(Some(4));
    entry_point.interface = None;
    let module = passthrough_module_with_layout(
        &device,
        vec![entry_point],
        Some(one_group_layout(&[entry], 0)),
    );
    let layout = |entries: &[BindGroupLayoutEntry]| {
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries,
        });
        device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        })
    };
    let matching = layout(&[entry]);
    wgpu_test::valid(&device, || {
        compute_pipeline(&device, &module, Some(&matching))
    });
    let other = layout(&[storage_entry(1, Some(4))]);
    wgpu_test::fail(
        &device,
        || compute_pipeline(&device, &module, Some(&other)),
        Some("not the layout"),
    );
}

#[test]
fn described_stage_rejects_pipeline_constants() {
    let (device, _queue) = device(Limits::default());
    let module = passthrough_module(&device, vec![described_buffer(Some(4))]);
    wgpu_test::fail(
        &device,
        || {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: None,
                compilation_options: PipelineCompilationOptions {
                    constants: &[("x", 1.0)],
                    ..Default::default()
                },
                cache: None,
            })
        },
        Some("Pipeline constants cannot be set"),
    );
}

/// A described vertex entry point that reads a `vec2<f32>` attribute at location 0, compiled for
/// `vertex_buffers` on Metal.
fn attribute_entry_point(
    vertex_buffers: Vec<PassthroughVertexBufferLayout>,
) -> PassthroughShaderEntryPoint<'static> {
    PassthroughShaderEntryPoint {
        name: "vs".into(),
        metal: PassthroughMetalInfo {
            vertex_buffers: vertex_buffers.into(),
            ..Default::default()
        },
        interface: Some(PassthroughEntryPointInterfaceInfo {
            inputs: vec![PassthroughVarying::UserDefined {
                location: 0,
                ty: PassthroughVaryingType {
                    scalar: PassthroughScalarType::F32,
                    components: 2,
                },
                interpolation: None,
                sampling: None,
                per_primitive: false,
                blend_src: None,
            }]
            .into(),
            outputs: vec![PassthroughVarying::BuiltIn(BuiltIn::Position {
                invariant: false,
            })]
            .into(),
            ..empty_interface(ShaderStage::Vertex)
        }),
        ..Default::default()
    }
}

/// A passthrough module with SPIR-V and, if `msl`, MSL code.
fn module_with_code(
    device: &Device,
    entry_points: Vec<PassthroughShaderEntryPoint<'static>>,
    msl: bool,
) -> ShaderModule {
    // SAFETY: The noop backend never runs the shader.
    unsafe {
        device.create_shader_module_passthrough(ShaderModuleDescriptorPassthrough {
            entry_points: entry_points.into(),
            layout: Some(PassthroughPipelineLayout::default()),
            spirv: Some(Cow::Borrowed(&[0x0723_0203])),
            msl: msl.then_some(Cow::Borrowed("")),
            ..Default::default()
        })
    }
}

fn float32x2_buffer(array_stride: u64) -> PassthroughVertexBufferLayout {
    PassthroughVertexBufferLayout {
        array_stride,
        step_mode: VertexStepMode::Vertex,
        attributes: vertex_attr_array![0 => Float32x2].to_vec(),
    }
}

#[test]
fn metal_vertex_entry_point_must_give_vertex_buffers() {
    let (device, _queue) = device(Limits::default());
    wgpu_test::fail(
        &device,
        || module_with_code(&device, vec![attribute_entry_point(vec![])], true),
        Some("must give the vertex buffers it was compiled for"),
    );
    wgpu_test::valid(&device, || {
        module_with_code(&device, vec![attribute_entry_point(vec![])], false)
    });
    wgpu_test::valid(&device, || {
        module_with_code(
            &device,
            vec![attribute_entry_point(vec![float32x2_buffer(8)])],
            true,
        )
    });

    // Without vertex attributes, there is nothing to fetch.
    let mut no_attributes = attribute_entry_point(vec![]);
    no_attributes.interface.as_mut().unwrap().inputs = Cow::Borrowed(&[]);
    wgpu_test::valid(&device, || {
        module_with_code(&device, vec![no_attributes], true)
    });
}

/// Create a render pipeline from the vertex entry point `vs` of `module`, with `buffers`.
fn vertex_pipeline(device: &Device, module: &ShaderModule, buffers: &[Option<VertexBufferLayout>]) {
    let _ = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: VertexState {
            module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers,
        },
        primitive: Default::default(),
        depth_stencil: Some(DepthStencilState {
            format: TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    });
}

#[test]
fn pipeline_vertex_buffers_must_match_metal_vertex_buffers() {
    let (device, _queue) = device(Limits::default());
    let module = module_with_code(
        &device,
        vec![attribute_entry_point(vec![float32x2_buffer(8)])],
        true,
    );
    let attributes = vertex_attr_array![0 => Float32x2];
    let buffer = |array_stride| {
        Some(VertexBufferLayout {
            array_stride,
            step_mode: VertexStepMode::Vertex,
            attributes: &attributes,
        })
    };
    let unused = Some(VertexBufferLayout {
        array_stride: 0,
        step_mode: VertexStepMode::Vertex,
        attributes: &[],
    });
    wgpu_test::valid(&device, || vertex_pipeline(&device, &module, &[buffer(8)]));
    // Unused slots after the last buffer don't change the buffers' indices.
    wgpu_test::valid(&device, || {
        vertex_pipeline(&device, &module, &[buffer(8), None, unused.clone()])
    });

    let instance = Some(VertexBufferLayout {
        step_mode: VertexStepMode::Instance,
        ..buffer(8).unwrap()
    });
    for buffers in [
        vec![buffer(16)],
        vec![instance],
        vec![None, buffer(8)],
        vec![unused, buffer(8)],
    ] {
        wgpu_test::fail(
            &device,
            || vertex_pipeline(&device, &module, &buffers),
            Some("not the ones the passthrough vertex entry point was compiled for"),
        );
    }
}

#[test]
fn metal_info_is_validated() {
    let resource = |binding| ResourceBinding { group: 0, binding };
    let with_metal = |metal: PassthroughMetalInfo<'static>| PassthroughShaderEntryPoint {
        metal,
        ..described_buffer(Some(4))
    };
    assert_entry_point_rejected(
        with_metal(PassthroughMetalInfo {
            threadgroup_memory_lengths: vec![16384, 1].into(),
            ..Default::default()
        }),
        "exceeds the limit",
    );
    assert_entry_point_rejected(
        with_metal(PassthroughMetalInfo {
            threadgroup_memory_lengths: vec![0; 32].into(),
            ..Default::default()
        }),
        "at most 31 are allowed",
    );
    assert_entry_point_rejected(
        with_metal(PassthroughMetalInfo {
            sized_buffers: vec![resource(0); 9].into(),
            ..Default::default()
        }),
        "Metal sized buffers, but at most 8 are allowed",
    );

    let (device, _queue) = device(Limits::default());
    wgpu_test::valid(&device, || {
        passthrough_module(
            &device,
            vec![with_metal(PassthroughMetalInfo {
                sized_buffers: vec![resource(0)].into(),
                threadgroup_memory_lengths: vec![16384].into(),
                ..Default::default()
            })],
        )
    });
}

#[test]
fn gl_info_is_validated() {
    let resource = |binding| ResourceBinding { group: 0, binding };
    let with_gl = |gl: PassthroughGlInfo<'static>| PassthroughShaderEntryPoint {
        gl,
        ..described_buffer(Some(4))
    };
    let immediate = |ty, offset| PassthroughGlImmediate {
        name: "_immediates_binding_cs.value".into(),
        ty,
        offset,
    };
    let vec4 = GlslUniformType::Vector {
        size: GlslVectorSize::Quad,
        scalar: GlslScalar::F32,
    };
    let limits = Limits {
        max_immediate_size: 64,
        ..Default::default()
    };
    let rejected = [
        (
            PassthroughGlInfo {
                immediates: vec![immediate(
                    GlslUniformType::Matrix {
                        columns: GlslVectorSize::Bi,
                        rows: GlslVectorSize::Bi,
                        scalar: GlslScalar::I32,
                    },
                    0,
                )]
                .into(),
                ..Default::default()
            },
            "is not supported",
        ),
        (
            PassthroughGlInfo {
                immediates: vec![immediate(vec4, 2)].into(),
                ..Default::default()
            },
            "not 4-byte aligned",
        ),
        (
            PassthroughGlInfo {
                immediates: vec![immediate(vec4, 56)].into(),
                ..Default::default()
            },
            "ends past the immediate data size limit",
        ),
        (
            PassthroughGlInfo {
                immediates: vec![immediate(GlslUniformType::Scalar(GlslScalar::F32), 0); 17].into(),
                ..Default::default()
            },
            "at most 16 are allowed",
        ),
        (
            PassthroughGlInfo {
                immediates: vec![PassthroughGlImmediate {
                    name: "a\0b".into(),
                    ..immediate(vec4, 0)
                }]
                .into(),
                ..Default::default()
            },
            "contains a NUL character",
        ),
        (
            PassthroughGlInfo {
                resource_names: vec![("a\0b".into(), resource(0))].into(),
                ..Default::default()
            },
            "contains a NUL character",
        ),
    ];
    for (gl, expected) in rejected {
        let (device, _queue) = device(limits.clone());
        wgpu_test::fail(
            &device,
            || passthrough_module(&device, vec![with_gl(gl.clone())]),
            Some(expected),
        );
    }

    let (device, _queue) = device(limits);
    wgpu_test::valid(&device, || {
        passthrough_module(
            &device,
            vec![with_gl(PassthroughGlInfo {
                resource_names: vec![("data_block_0Compute".into(), resource(0))].into(),
                immediates: vec![immediate(vec4, 48)].into(),
            })],
        )
    });
}

#[test]
fn clip_distance_count_is_bounded() {
    let mut entry_point = described_buffer(Some(4));
    entry_point.interface = None;
    entry_point.clip_distance_count = 9;
    assert_entry_point_rejected(entry_point, "Clip distance count 9");
}

#[test]
fn duplicate_described_entry_points_are_rejected() {
    let (device, _queue) = device(Limits::default());
    wgpu_test::fail(
        &device,
        || {
            passthrough_module(
                &device,
                vec![described_buffer(Some(4)), described_buffer(Some(4))],
            )
        },
        Some("same name and stage"),
    );
}

#[test]
fn metal_entry_point_names_must_be_unique() {
    let (device, _queue) = device(Limits::default());
    let entry_points = || {
        vec![
            PassthroughShaderEntryPoint {
                name: "main".into(),
                interface: Some(empty_interface(ShaderStage::Vertex)),
                ..Default::default()
            },
            PassthroughShaderEntryPoint {
                name: "main".into(),
                interface: Some(empty_interface(ShaderStage::Fragment)),
                ..Default::default()
            },
        ]
    };
    wgpu_test::fail(
        &device,
        || module_with_code(&device, entry_points(), true),
        Some("Metal does not allow"),
    );
    wgpu_test::valid(&device, || module_with_code(&device, entry_points(), false));
}

#[test]
fn description_rejects_binding_arrays() {
    let (device, _queue) = device(Limits::default());
    let entry = BindGroupLayoutEntry {
        count: core::num::NonZeroU32::new(2),
        ..storage_entry(0, Some(4))
    };
    wgpu_test::fail(
        &device,
        || {
            passthrough_module_with_layout(
                &device,
                vec![described_buffer(Some(4))],
                Some(one_group_layout(&[entry], 0)),
            )
        },
        Some("binding array"),
    );
}

#[test]
fn description_rejects_multi_dimensional_subgroup_built_ins() {
    let (device, _queue) = Device::noop(&DeviceDescriptor {
        required_features: Features::PASSTHROUGH_SHADERS | Features::SUBGROUP,
        ..Default::default()
    });
    let module = |workgroup_size| {
        let entry_point = PassthroughShaderEntryPoint {
            name: "main".into(),
            workgroup_size,
            interface: Some(PassthroughEntryPointInterfaceInfo {
                inputs: vec![PassthroughVarying::BuiltIn(BuiltIn::SubgroupId)].into(),
                ..empty_interface(ShaderStage::Compute)
            }),
            ..Default::default()
        };
        passthrough_module(&device, vec![entry_point])
    };
    wgpu_test::fail(
        &device,
        || module((8, 2, 1)),
        Some("workgroup size of 1 in y and z"),
    );
    wgpu_test::valid(&device, || module((16, 1, 1)));
}

#[test]
fn module_layout_ignores_empty_middle_groups() {
    let (device, _queue) = device(Limits::default());
    let entry = storage_entry(0, Some(4));
    let mut entry_point = described_buffer(Some(4));
    entry_point.interface = None;
    let module = passthrough_module_with_layout(
        &device,
        vec![entry_point],
        Some(PassthroughPipelineLayout {
            bind_group_layouts: vec![Cow::Owned(vec![]), Cow::Owned(vec![entry])].into(),
            immediate_size: 0,
        }),
    );
    let bgl = |entries: &[BindGroupLayoutEntry]| {
        device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries,
        })
    };
    let (empty, group) = (bgl(&[]), bgl(&[entry]));
    let layout = |groups: &[Option<&BindGroupLayout>]| {
        device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: groups,
            immediate_size: 0,
        })
    };
    for groups in [[None, Some(&group)], [Some(&empty), Some(&group)]] {
        let layout = layout(&groups);
        wgpu_test::valid(&device, || {
            compute_pipeline(&device, &module, Some(&layout))
        });
    }
    let shifted = layout(&[Some(&group)]);
    wgpu_test::fail(
        &device,
        || compute_pipeline(&device, &module, Some(&shifted)),
        Some("not the layout"),
    );
}

#[test]
fn mixed_pipeline_checks_passthrough_layout() {
    let (device, _queue) = device(Limits::default());
    let vertex = device.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(
            "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4(0.0); }".into(),
        ),
    });
    let fragment_entry_point = |name: &str| PassthroughShaderEntryPoint {
        name: name.to_owned().into(),
        interface: Some(PassthroughEntryPointInterfaceInfo {
            outputs: vec![PassthroughVarying::UserDefined {
                location: 0,
                ty: PassthroughVaryingType {
                    scalar: PassthroughScalarType::F32,
                    components: 4,
                },
                interpolation: None,
                sampling: None,
                per_primitive: false,
                blend_src: None,
            }]
            .into(),
            ..empty_interface(ShaderStage::Fragment)
        }),
        ..Default::default()
    };
    let fragment = passthrough_module_with_layout(
        &device,
        vec![fragment_entry_point("fs")],
        Some(PassthroughPipelineLayout::default()),
    );
    wgpu_test::valid(&device, || {
        render_pipeline(&device, None, (&vertex, None), (&fragment, None))
    });

    let entry = BindGroupLayoutEntry {
        visibility: ShaderStages::FRAGMENT,
        ..storage_entry(0, Some(4))
    };
    let fragment = passthrough_module_with_layout(
        &device,
        vec![fragment_entry_point("fs")],
        Some(one_group_layout(&[entry], 0)),
    );
    wgpu_test::fail(
        &device,
        || render_pipeline(&device, None, (&vertex, None), (&fragment, None)),
        Some("passthrough shader module was compiled for"),
    );
}

#[test]
fn binding_options_query() {
    let (device, _queue) = device(Limits::default());
    let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[storage_entry(0, Some(4))],
    });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let float32 = [Some(VertexBufferLayout {
        array_stride: 8,
        step_mode: VertexStepMode::Vertex,
        attributes: &vertex_attr_array![0 => Float32x2],
    })];
    assert!(matches!(
        device.passthrough_binding_options(&layout, &float32),
        Some(wgpu::hal::NagaBindingOptions::None)
    ));

    // The device doesn't have `VERTEX_ATTRIBUTE_64BIT`.
    let float64 = [Some(VertexBufferLayout {
        array_stride: 8,
        step_mode: VertexStepMode::Vertex,
        attributes: &vertex_attr_array![0 => Float64],
    })];
    assert!(device
        .passthrough_binding_options(&layout, &float64)
        .is_none());

    assert!(device
        .passthrough_binding_options(&layout, &vec![None; 9])
        .is_none());

    let (other_device, _other_queue) = self::device(Limits::default());
    assert!(other_device
        .passthrough_binding_options(&layout, &[])
        .is_none());
}
