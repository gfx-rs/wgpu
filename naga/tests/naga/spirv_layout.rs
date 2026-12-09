#![cfg(all(feature = "wgsl-in", spv_out))]

use naga::{
    back::spv,
    valid::{Capabilities, ValidationFlags, Validator},
};

use crate::validate_spirv_words as validate_words;

#[track_caller]
fn parse_and_validate(source: &str) -> (naga::Module, naga::valid::ModuleInfo) {
    let module = match naga::front::wgsl::parse_str(source) {
        Ok(module) => module,
        Err(error) => panic!("{}", error.emit_to_string(source)),
    };
    let info = match Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module) {
        Ok(info) => info,
        Err(error) => panic!("{}", error.emit_to_string(source)),
    };
    (module, info)
}

#[track_caller]
fn write_and_validate(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    options: &spv::Options,
    pipeline: Option<&spv::PipelineOptions>,
    environment: &str,
    context: &str,
) -> Vec<u32> {
    let words = match spv::write_vec(module, info, options, pipeline) {
        Ok(words) => words,
        Err(error) => panic!("{context}: spv::write_vec failed: {error:?}"),
    };
    validate_words(&words, environment, context);
    words
}

const REGIME_TARGETS: [((u8, u8), &str); 3] = [
    ((1, 0), "vulkan1.0"),
    ((1, 4), "vulkan1.1spv1.4"),
    ((1, 5), "vulkan1.2"),
];

#[track_caller]
fn validate_layouts(source: &str) -> Vec<u32> {
    let (module, info) = parse_and_validate(source);
    let mut spv15_words = Vec::new();
    for (version, environment) in REGIME_TARGETS {
        let options = spv::Options {
            lang_version: version,
            zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
            ..Default::default()
        };
        let words = write_and_validate(
            &module,
            &info,
            &options,
            None,
            environment,
            &format!("SPIR-V {version:?}\n{source}"),
        );
        if version == (1, 5) {
            spv15_words = words;
        }
    }
    spv15_words
}

fn layout_decorated_types(
    binary: &rspirv::dr::Module,
    include_block: bool,
) -> naga::FastHashSet<u32> {
    use rspirv::dr::Operand;
    use rspirv::spirv::{Decoration, Op};

    binary
        .annotations
        .iter()
        .filter(|inst| matches!(inst.class.opcode, Op::Decorate | Op::MemberDecorate))
        .filter(|inst| {
            inst.operands.iter().any(|op| match *op {
                Operand::Decoration(
                    Decoration::Offset
                    | Decoration::ArrayStride
                    | Decoration::MatrixStride
                    | Decoration::ColMajor
                    | Decoration::RowMajor,
                ) => true,
                Operand::Decoration(Decoration::Block | Decoration::BufferBlock) => include_block,
                _ => false,
            })
        })
        .filter_map(|inst| match inst.operands.first() {
            Some(&Operand::IdRef(id)) => Some(id),
            _ => None,
        })
        .collect()
}

fn explicit_layout_types(binary: &rspirv::dr::Module) -> naga::FastHashSet<u32> {
    layout_decorated_types(binary, true)
}

fn pointer_pointee_map(binary: &rspirv::dr::Module) -> naga::FastHashMap<u32, u32> {
    use rspirv::dr::Operand;
    use rspirv::spirv::Op;

    binary
        .types_global_values
        .iter()
        .filter(|inst| inst.class.opcode == Op::TypePointer)
        .filter_map(|inst| match (inst.result_id, inst.operands.get(1)) {
            (Some(res_id), Some(&Operand::IdRef(pointee))) => Some((res_id, pointee)),
            _ => None,
        })
        .collect()
}

fn composite_types(binary: &rspirv::dr::Module) -> naga::FastHashSet<u32> {
    use rspirv::spirv::Op;

    binary
        .types_global_values
        .iter()
        .filter(|i| matches!(i.class.opcode, Op::TypeStruct | Op::TypeArray))
        .filter_map(|i| i.result_id)
        .collect()
}

#[track_caller]
fn entry_point_id(binary: &rspirv::dr::Module) -> u32 {
    match binary.entry_points[0].operands[1] {
        rspirv::dr::Operand::IdRef(id) => id,
        ref other => panic!("unexpected entry point operand: {other:?}"),
    }
}

fn type_transitively_has_explicit_layout(
    binary: &rspirv::dr::Module,
    explicit: &naga::FastHashSet<u32>,
    root_ty: u32,
) -> bool {
    use rspirv::dr::Operand;
    use rspirv::spirv::Op;

    let mut children_map: naga::FastHashMap<u32, &[Operand]> = naga::FastHashMap::default();
    for inst in &binary.types_global_values {
        let deps = match inst.class.opcode {
            Op::TypeStruct => inst.operands.as_slice(),
            Op::TypeArray => inst.operands.get(..1).unwrap_or_default(),
            _ => continue,
        };
        if let Some(res_id) = inst.result_id {
            children_map.insert(res_id, deps);
        }
    }
    let mut stack = vec![root_ty];
    let mut visited = naga::FastHashSet::default();
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        if explicit.contains(&ty) {
            return true;
        }
        if let Some(children) = children_map.get(&ty).copied() {
            for op in children {
                if let Operand::IdRef(child) = *op {
                    stack.push(child);
                }
            }
        }
    }
    false
}

fn count_opcode(binary: &rspirv::dr::Module, op: rspirv::spirv::Op) -> usize {
    binary
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|inst| inst.class.opcode == op)
        .count()
}

#[track_caller]
fn assert_workgroup_variable_initializers(
    binary: &rspirv::dr::Module,
    expect_native: bool,
    context: &str,
) {
    use rspirv::dr::Operand;
    use rspirv::spirv::{Op, StorageClass};

    let pointees = pointer_pointee_map(binary);
    let mut wg_vars = 0usize;
    for inst in &binary.types_global_values {
        if inst.class.opcode != Op::Variable
            || inst.operands.first() != Some(&Operand::StorageClass(StorageClass::Workgroup))
        {
            continue;
        }
        wg_vars += 1;
        let pointee = pointees[&inst.result_type.unwrap()];
        if expect_native {
            let &[Operand::StorageClass(StorageClass::Workgroup), Operand::IdRef(init_id)] =
                inst.operands.as_slice()
            else {
                panic!(
                    "{context}: Native Workgroup OpVariable must carry OpConstantNull, got {:?}",
                    inst.operands
                );
            };
            let init_inst = binary
                .types_global_values
                .iter()
                .find(|i| i.result_id == Some(init_id))
                .unwrap();
            assert_eq!(init_inst.class.opcode, Op::ConstantNull, "{context}");
            assert_eq!(init_inst.result_type, Some(pointee), "{context}");
        } else {
            assert_eq!(
                inst.operands.len(),
                1,
                "{context}: non-Native Workgroup OpVariable must omit Initializer"
            );
        }
    }
    assert!(
        wg_vars > 0,
        "{context}: expected at least one Workgroup variable"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn implicit_aggregate_layouts_validate_across_spirv_versions_and_init_modes() {
    const TARGETS: [((u8, u8), &str); 5] = [
        ((1, 0), "vulkan1.0"),
        ((1, 3), "vulkan1.1"),
        ((1, 4), "vulkan1.1spv1.4"),
        ((1, 5), "vulkan1.2"),
        ((1, 6), "vulkan1.3"),
    ];

    let (module, info) = parse_and_validate(
        r#"
        struct Item {
            @size(32) tag: u32,
            values: array<vec3<u32>, 3>,
            matrix: mat2x2<f32>,
        }
        alias Values = array<array<Item, 2>, 3>;
        @group(0) @binding(0) var<storage, read> input: Values;
        @group(0) @binding(1) var<storage, read_write> output: Values;
        var<workgroup> scratch: Values;
        var<private> cached: Values;
        @compute @workgroup_size(1) fn main() {
            scratch = input;
            cached = scratch;
            var local = cached;
            output = local;
        }
        "#,
    );
    for (version, environment) in TARGETS {
        let modes: &[spv::ZeroInitializeWorkgroupMemoryMode] = if version >= (1, 4) {
            &[
                spv::ZeroInitializeWorkgroupMemoryMode::Polyfill,
                spv::ZeroInitializeWorkgroupMemoryMode::Native,
            ]
        } else {
            &[spv::ZeroInitializeWorkgroupMemoryMode::Polyfill]
        };
        for &init_mode in modes {
            let options = spv::Options {
                lang_version: version,
                zero_initialize_workgroup_memory: init_mode,
                ..Default::default()
            };
            let init_ctx = format!("SPIR-V {version:?} {init_mode:?}");
            let words = write_and_validate(&module, &info, &options, None, environment, &init_ctx);
            let binary = rspirv::dr::load_words(words).unwrap();
            assert_workgroup_variable_initializers(
                &binary,
                init_mode == spv::ZeroInitializeWorkgroupMemoryMode::Native,
                &init_ctx,
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn bounded_array_layout_conversions_scale_o1_in_code_size() {
    let mut spv10_word_counts = Vec::new();

    for length in [16, 400] {
        let source = format!(
            r#"
            struct Item {{ @size(32) tag: u32, value: u32 }}
            alias Values = array<Item, {length}>;
            @group(0) @binding(0) var<storage, read> input: Values;
            @group(0) @binding(1) var<storage, read_write> output: Values;
            var<workgroup> scratch: Values;
            @compute @workgroup_size(1) fn main() {{ scratch = input; output = scratch; }}
            "#,
        );
        let (module, info) = parse_and_validate(&source);
        let words_10 = write_and_validate(
            &module,
            &info,
            &spv::Options {
                lang_version: (1, 0),
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                ..Default::default()
            },
            None,
            "vulkan1.0",
            &format!("SPIR-V 1.0 array length {length}"),
        );
        spv10_word_counts.push(words_10.len());
        let bin_10 = rspirv::dr::load_words(words_10).unwrap();
        assert_eq!(count_opcode(&bin_10, rspirv::spirv::Op::Phi), 0);
        assert_eq!(count_opcode(&bin_10, rspirv::spirv::Op::ULessThan), 2);

        let options_14 = spv::Options {
            lang_version: (1, 4),
            zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
            ..Default::default()
        };
        let words_14 = write_and_validate(
            &module,
            &info,
            &options_14,
            None,
            "vulkan1.1spv1.4",
            &format!("SPIR-V 1.4 array length {length}"),
        );
        let bin_14 = rspirv::dr::load_words(words_14).unwrap();
        assert_eq!(count_opcode(&bin_14, rspirv::spirv::Op::CopyLogical), 2);
        assert_eq!(count_opcode(&bin_14, rspirv::spirv::Op::FunctionCall), 0);
    }

    assert!(
        spv10_word_counts[1] < spv10_word_counts[0] * 3,
        "{spv10_word_counts:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn aggregate_array_transfers_between_memory_spaces() {
    validate_layouts(
        r#"
        alias Values = array<vec3<f32>, 4>;
        struct AtomicBox { @size(32) tag: u32, count: atomic<u32> }
        @group(0) @binding(0) var<storage, read> input: Values;
        @group(0) @binding(1) var<storage, read_write> output: Values;
        @group(0) @binding(2) var<storage, read_write> buffer_counters: array<atomic<u32>, 2>;
        var<workgroup> scratch: Values;
        var<workgroup> scratch_anon: array<vec3<f32>, 4>;
        var<workgroup> wg_atomics: array<AtomicBox, 2>;
        var<private> cached: Values;
        fn identity(value: Values) -> Values { return value; }
        @compute @workgroup_size(1) fn main() {
            atomicStore(&wg_atomics[1].count, 8u);
            var local = identity(input);
            scratch = array<vec3<f32>, 4>(local[0], local[1], local[2], local[3]);
            scratch_anon = scratch;
            scratch = scratch_anon;
            cached = identity(scratch);
            local = cached;
            local[0].x += f32(atomicLoad(&wg_atomics[1].count));
            atomicAdd(&buffer_counters[1], atomicLoad(&wg_atomics[1].count));
            output = identity(local);
        }
        "#,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn function_pointer_parameters_transfer_workgroup_values() {
    validate_layouts(
        r#"
        struct Item {
            @size(32) tag: u32,
            values: array<vec3<u32>, 2>,
        }
        var<workgroup> scratch: Item;
        var<private> priv_slot: Item;
        @group(0) @binding(0) var<storage, read> input: Item;
        @group(0) @binding(1) var<storage, read_write> output: Item;
        fn set_fn(pointer: ptr<function, Item>, value: Item) {
            *pointer = value;
        }
        fn get_fn(pointer: ptr<function, Item>) -> Item {
            return *pointer;
        }
        fn set_priv(pointer: ptr<private, Item>, value: Item) {
            *pointer = value;
        }
        fn get_priv(pointer: ptr<private, Item>) -> Item {
            return *pointer;
        }
        @compute @workgroup_size(1) fn main() {
            var local: Item;
            set_fn(&local, input);
            set_priv(&priv_slot, get_fn(&local));
            scratch = get_priv(&priv_slot);
            output = scratch;
        }
        "#,
    );
}

const INITIALIZERS: &str = r#"
    struct Item {
        tag: u32,
        values: array<vec3<f32>, 2>,
        matrix: mat2x2<f32>,
    }
    struct Mixed {
        tag: u32,
        inner: Item,
    }
    const FIRST = Item(7u, array(vec3(1.0, 2.0, 3.0), vec3(4.0, 5.0, 6.0)), mat2x2(vec2(7.0, 8.0), vec2(9.0, 10.0)));
    const SECOND = Item(11u, array(vec3(21.0, 22.0, 23.0), vec3(24.0, 25.0, 26.0)), mat2x2(vec2(27.0, 28.0), vec2(29.0, 30.0)));
    const PAIR = array<Item, 2>(FIRST, SECOND);
    const C_MIXED = Mixed(9u, Item());
    var<private> cached = FIRST;
    var<private> cached_pair = PAIR;
    var<workgroup> scratch: Item;
    var<workgroup> scratch_pair: array<Item, 2>;
    @group(0) @binding(0) var<storage, read_write> output: array<Item, 4>;
    @compute @workgroup_size(1) fn main() {
        var local = SECOND;
        var local_pair = array<Item, 2>(SECOND, FIRST);
        var local_a: Item;
        var local_b: Item;
        var local_mixed = C_MIXED;
        scratch = cached;
        scratch_pair = cached_pair;
        output[0] = scratch;
        output[1] = local;
        output[2] = scratch_pair[1];
        output[3] = local_pair[0];
        output[3].tag += local_mixed.tag + local_a.tag + local_b.tag + local_mixed.inner.tag;
    }
"#;

fn constant_leaves(module: &rspirv::dr::Module, id: u32) -> Vec<Option<u32>> {
    use rspirv::{dr::Operand, spirv::Op};
    let instruction = module
        .types_global_values
        .iter()
        .find(|instruction| instruction.result_id == Some(id))
        .unwrap();
    match instruction.class.opcode {
        Op::ConstantNull => vec![None],
        Op::ConstantComposite => instruction
            .operands
            .iter()
            .flat_map(|operand| match *operand {
                Operand::IdRef(id) => constant_leaves(module, id),
                _ => panic!("unexpected constant operand {operand:?}"),
            })
            .collect(),
        Op::Constant => instruction
            .operands
            .iter()
            .map(|operand| match *operand {
                Operand::LiteralBit32(value) => Some(value),
                _ => panic!("unexpected literal {operand:?}"),
            })
            .collect(),
        _ => panic!("unexpected constant instruction {instruction:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn nonzero_private_and_function_initializers_preserve_contents() {
    use rspirv::{
        dr::Operand,
        spirv::{Op, StorageClass},
    };
    let words = validate_layouts(INITIALIZERS);
    let binary = rspirv::dr::load_words(words).unwrap();
    let explicit = explicit_layout_types(&binary);
    let composites = composite_types(&binary);
    let implicit_null_ids: Vec<u32> = binary
        .types_global_values
        .iter()
        .filter(|i| {
            i.class.opcode == Op::ConstantNull
                && i.result_type
                    .is_some_and(|ty| composites.contains(&ty) && !explicit.contains(&ty))
        })
        .filter_map(|i| i.result_id)
        .collect();
    assert_eq!(
        implicit_null_ids.len(),
        1,
        "implicit Item OpConstantNull must be deduplicated across local_a/local_b/C_MIXED"
    );
    let initializers: Vec<_> = binary
        .types_global_values
        .iter()
        .chain(
            binary
                .functions
                .iter()
                .flat_map(|function| &function.blocks)
                .flat_map(|block| &block.instructions),
        )
        .filter_map(|instruction| {
            if instruction.class.opcode != Op::Variable {
                return None;
            }
            match instruction.operands.as_slice() {
                &[Operand::StorageClass(class), Operand::IdRef(initializer)] => {
                    Some((class, constant_leaves(&binary, initializer)))
                }
                _ => None,
            }
        })
        .collect();
    let mut first = vec![Some(7)];
    first.extend((1..=10).map(|value| Some((value as f32).to_bits())));
    let mut second = vec![Some(11)];
    second.extend((21..=30).map(|value| Some((value as f32).to_bits())));
    let mut first_then_second = first.clone();
    first_then_second.extend_from_slice(&second);
    let mut second_then_first = second.clone();
    second_then_first.extend_from_slice(&first);
    assert!(initializers.contains(&(StorageClass::Private, first)));
    assert!(initializers.contains(&(StorageClass::Private, first_then_second)));
    assert!(initializers.contains(&(StorageClass::Function, second)));
    assert!(initializers.contains(&(StorageClass::Function, second_then_first)));
    assert!(initializers.contains(&(StorageClass::Function, vec![Some(9), None])));
    assert_eq!(
        initializers
            .iter()
            .filter(|&&(sc, ref leaves)| sc == StorageClass::Function && leaves.as_slice() == [None])
            .count(),
        2
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn dynamic_by_value_array_spills_use_implicit_function_layout() {
    use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};

    let (ov_mod, ov_info) = parse_and_validate(
        r#"
        override N: u32 = 4u;
        var<workgroup> wg: array<u32, N>;
        @group(0) @binding(0) var<storage, read_write> out: u32;
        @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) idx: u32) {
            wg[idx % 4u] = idx + 1u;
            out = wg[0];
        }
        "#,
    );
    let _ = write_and_validate(
        &ov_mod,
        &ov_info,
        &spv::Options {
            lang_version: (1, 0),
            zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::Polyfill,
            ..Default::default()
        },
        None,
        "vulkan1.0",
        "override-sized workgroup array Polyfill (1, 0)",
    );

    let (spill_mod, spill_info) = parse_and_validate(
        r#"
        struct Item {
            @size(32) tag: u32,
            vals: array<vec3<u32>, 2>,
            mat: mat3x3<f32>,
        }
        @group(0) @binding(0) var<storage, read> in_items: array<Item, 3>;
        @group(0) @binding(1) var<storage, read> dyn_idx: array<u32, 3>;
        @group(0) @binding(2) var<storage, read_write> out_items: array<Item, 3>;
        var<workgroup> wg_items: array<Item, 3>;

        fn pick_by_value(items: array<Item, 3>, idx: u32) -> Item {
            return items[idx];
        }

        fn make_values() -> array<Item, 3> {
            return in_items;
        }

        @compute @workgroup_size(1)
        fn main() {
            let by_value_wg = wg_items;
            out_items[0] = pick_by_value(in_items, dyn_idx[0]);
            out_items[1] = by_value_wg[dyn_idx[1]];
            out_items[2] = make_values()[dyn_idx[2]];
        }
        "#,
    );
    for policy in [
        BoundsCheckPolicy::Restrict,
        BoundsCheckPolicy::ReadZeroSkipWrite,
    ] {
        for (version, environment) in [((1, 0), "vulkan1.0"), ((1, 5), "vulkan1.2")] {
            let _ = write_and_validate(
                &spill_mod,
                &spill_info,
                &spv::Options {
                    lang_version: version,
                    zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                    bounds_check_policies: BoundsCheckPolicies {
                        index: policy,
                        buffer: policy,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                None,
                environment,
                &format!("composite by-value array spills {policy:?} {version:?}"),
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn mesh_and_task_payload_use_implicit_layout_while_preserving_buffer_layout() {
    let (module, info) = parse_and_validate(
        r#"
        enable wgpu_mesh_shader;
        enable clip_distances;
        struct Payload {
            @size(32) count: u32,
            values: array<vec3<f32>, 2>,
            matrix: mat3x3<f32>,
        }
        struct VertexOutput {
            @builtin(position) position: vec4<f32>,
            @builtin(clip_distances) clip_distances: array<f32, 2>,
            @location(0) value: f32,
        }
        struct PrimitiveOutput {
            @builtin(triangle_indices) indices: vec3<u32>,
        }
        struct MeshOutput {
            @builtin(vertices) vertices: array<VertexOutput, 3>,
            @builtin(primitives) primitives: array<PrimitiveOutput, 1>,
            @builtin(vertex_count) vertex_count: u32,
            @builtin(primitive_count) primitive_count: u32,
        }
        var<task_payload> payload: Payload;
        var<workgroup> wg_scratch: array<Payload, 2>;
        var<workgroup> mesh_output: MeshOutput;
        @group(0) @binding(0) var<storage, read_write> buffer_payload: Payload;

        @task @payload(payload) @workgroup_size(1)
        fn ts_main() -> @builtin(mesh_task_size) vec3<u32> {
            wg_scratch[0] = buffer_payload;
            payload = wg_scratch[0];
            payload.count += 1u;
            return vec3(1u, 1u, 1u);
        }

        @mesh(mesh_output) @payload(payload) @workgroup_size(1)
        fn ms_main() {
            buffer_payload = payload;
            mesh_output.vertex_count = 3u;
            mesh_output.primitive_count = 1u;
            mesh_output.vertices[0].position = vec4(f32(payload.count), 0.0, 0.0, 1.0);
            mesh_output.vertices[1].position = vec4(1.0, 0.0, 0.0, 1.0);
            mesh_output.vertices[2].position = vec4(0.0, 1.0, 0.0, 1.0);
            mesh_output.vertices[0].clip_distances = array(0.25, 0.75);
            mesh_output.vertices[1].clip_distances = array(0.5, 1.0);
            mesh_output.vertices[2].clip_distances = array(0.0, 0.5);
            mesh_output.vertices[0].value = 1.0;
            mesh_output.vertices[1].value = 2.0;
            mesh_output.vertices[2].value = 3.0;
            mesh_output.primitives[0].indices = vec3(0u, 1u, 2u);
        }
        "#,
    );

    let ts_ep = spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Task,
        entry_point: "ts_main".into(),
    };
    let ms_ep = spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Mesh,
        entry_point: "ms_main".into(),
    };

    for (version, environment, mode, pipeline, expected_output_vars, expected_copy_logical) in [
        (
            (1, 4),
            "vulkan1.1spv1.4",
            spv::ZeroInitializeWorkgroupMemoryMode::Polyfill,
            None,
            3usize,
            2usize,
        ),
        (
            (1, 5),
            "vulkan1.2",
            spv::ZeroInitializeWorkgroupMemoryMode::Native,
            Some(&ts_ep),
            0,
            1,
        ),
        (
            (1, 5),
            "vulkan1.2",
            spv::ZeroInitializeWorkgroupMemoryMode::None,
            Some(&ms_ep),
            3,
            1,
        ),
    ] {
        use rspirv::dr::Operand;
        use rspirv::spirv::{Op, StorageClass};

        let ctx = format!("mesh + task_payload SPIR-V {version:?} {mode:?}, ep={pipeline:?}");
        let words = write_and_validate(
            &module,
            &info,
            &spv::Options {
                lang_version: version,
                zero_initialize_workgroup_memory: mode,
                ..Default::default()
            },
            pipeline,
            environment,
            &ctx,
        );
        let binary = rspirv::dr::load_words(words).unwrap();
        assert_workgroup_variable_initializers(
            &binary,
            mode == spv::ZeroInitializeWorkgroupMemoryMode::Native,
            &ctx,
        );
        let explicit = explicit_layout_types(&binary);
        let explicit_member_layout = layout_decorated_types(&binary, false);
        let pointees = pointer_pointee_map(&binary);
        let mut task_payload_vars = 0usize;
        let mut workgroup_vars = 0usize;
        let mut output_vars = 0usize;
        let mut storage_vars = 0usize;
        for inst in &binary.types_global_values {
            if inst.class.opcode != Op::Variable {
                continue;
            }
            let Some(&Operand::StorageClass(sc)) = inst.operands.first() else {
                continue;
            };
            let pointee = pointees[&inst.result_type.unwrap()];
            match sc {
                StorageClass::TaskPayloadWorkgroupEXT => {
                    task_payload_vars += 1;
                    assert!(
                        !type_transitively_has_explicit_layout(&binary, &explicit, pointee),
                        "TaskPayloadWorkgroupEXT variable references explicit-layout type %{pointee}"
                    );
                }
                StorageClass::Workgroup => {
                    workgroup_vars += 1;
                    assert!(
                        !type_transitively_has_explicit_layout(&binary, &explicit, pointee),
                        "Workgroup variable references explicit-layout type %{pointee}"
                    );
                }
                StorageClass::Output => {
                    output_vars += 1;
                    assert!(
                        !type_transitively_has_explicit_layout(
                            &binary,
                            &explicit_member_layout,
                            pointee,
                        ),
                        "Output variable references Offset/Stride-decorated type %{pointee}"
                    );
                }
                StorageClass::StorageBuffer => {
                    storage_vars += 1;
                    assert!(explicit.contains(&pointee));
                    let wrapper = binary
                        .types_global_values
                        .iter()
                        .find(|i| i.result_id == Some(pointee))
                        .unwrap();
                    let &[Operand::IdRef(payload_ty)] = wrapper.operands.as_slice() else {
                        panic!(
                            "expected 1-member Block wrapper, got {:?}",
                            wrapper.operands
                        );
                    };
                    assert!(explicit.contains(&payload_ty));
                }
                _ => {}
            }
        }
        assert_eq!(task_payload_vars, 1);
        assert_eq!(workgroup_vars, if pipeline.is_none() { 2 } else { 1 });
        assert_eq!(output_vars, expected_output_vars);
        assert_eq!(storage_vars, 1);
        assert_eq!(
            count_opcode(&binary, Op::CopyLogical),
            expected_copy_logical
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn ray_query_helpers_use_implicit_function_layout() {
    let (module, info) = parse_and_validate(
        r#"
        enable wgpu_ray_query;
        enable wgpu_ray_query_vertex_return;

        @group(0) @binding(0)
        var acc_struct: acceleration_structure<vertex_return>;
        @group(0) @binding(1)
        var<storage, read_write> out_data: array<vec4<f32>, 4>;

        @compute @workgroup_size(1)
        fn main() {
            var rq: ray_query<vertex_return>;
            rayQueryInitialize(
                &rq,
                acc_struct,
                RayDesc(0x04u, 0xFFu, 0.1, 100.0, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0)),
            );
            while (rayQueryProceed(&rq)) {
                let cand = rayQueryGetCandidateIntersection(&rq);
                let cand_v = getCandidateHitVertexPositions(&rq);
                if (cand.kind != 0u) {
                    out_data[0] = vec4<f32>(cand_v[0], cand.t);
                }
            }
            let comm = rayQueryGetCommittedIntersection(&rq);
            let comm_v = getCommittedHitVertexPositions(&rq);
            out_data[1] = vec4<f32>(comm_v[1], comm.t);
        }
        "#,
    );

    let _ = write_and_validate(
        &module,
        &info,
        &spv::Options {
            lang_version: (1, 5),
            ..Default::default()
        },
        None,
        "vulkan1.2",
        "ray_query SPIR-V (1, 5)",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn same_implicit_layout_copy_elides_copy_logical() {
    use rspirv::spirv::Op;

    let (direct_mod, direct_info) = parse_and_validate(
        r#"
        struct Item {
            @size(32) tag: u32,
            values: array<vec3<u32>, 2>,
        }
        var<workgroup> wg_src: array<Item, 2>;
        var<workgroup> wg_dst: array<Item, 2>;
        var<private> priv_src: array<Item, 2>;
        var<private> priv_dst: array<Item, 2>;

        @compute @workgroup_size(1)
        fn main() {
            wg_dst = wg_src;
            let named_copy = wg_dst;
            wg_src = named_copy;
            priv_dst = priv_src;
            var local_copy: array<Item, 2>;
            local_copy = wg_src;
            priv_dst = local_copy;
        }
        "#,
    );
    let words = write_and_validate(
        &direct_mod,
        &direct_info,
        &spv::Options {
            lang_version: (1, 5),
            zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
            ..Default::default()
        },
        None,
        "vulkan1.2",
        "same layout copy (1, 5)",
    );
    let binary = rspirv::dr::load_words(words).unwrap();
    assert_eq!(count_opcode(&binary, Op::CopyLogical), 0);

    let (rzsw_mod, rzsw_info) = parse_and_validate(
        r#"
        struct Item { @size(32) tag: u32, values: array<vec3<u32>, 2> }
        struct Compact { @size(32) tag: u32, tail: vec3<u32> }
        @group(0) @binding(0) var<uniform> idx: u32;
        var<workgroup> wg_src: array<Item, 4>;
        var<workgroup> wg_dst: array<Item, 4>;
        var<workgroup> wg_compact_src: array<Compact, 4>;
        var<workgroup> wg_compact_dst: array<Compact, 4>;
        var<private> priv_src: array<Item, 4>;
        var<private> priv_dst: array<Item, 4>;

        @compute @workgroup_size(1) fn main() {
            wg_dst[idx] = wg_src[idx];
            wg_compact_dst[idx] = wg_compact_src[idx];
            priv_dst[idx] = priv_src[idx];
        }
        "#,
    );
    for (version, environment) in [((1, 3), "vulkan1.1"), ((1, 5), "vulkan1.2")] {
        let words = write_and_validate(
            &rzsw_mod,
            &rzsw_info,
            &spv::Options {
                lang_version: version,
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                bounds_check_policies: naga::proc::BoundsCheckPolicies {
                    index: naga::proc::BoundsCheckPolicy::ReadZeroSkipWrite,
                    buffer: naga::proc::BoundsCheckPolicy::ReadZeroSkipWrite,
                    ..Default::default()
                },
                ..Default::default()
            },
            None,
            environment,
            &format!("same-implicit RZSW {version:?}"),
        );
        let binary = rspirv::dr::load_words(words).unwrap();
        for forbidden in [
            Op::CopyLogical,
            Op::FunctionCall,
            Op::CompositeConstruct,
            Op::CompositeExtract,
        ] {
            assert_eq!(
                count_opcode(&binary, forbidden),
                0,
                "SPIR-V {version:?} {forbidden:?}"
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn conditional_oob_accesses_sink_layout_conversion() {
    use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};

    for (label, wgsl, is_load) in [
        (
            "explicit_to_implicit_store",
            r#"
            struct Item { @size(32) tag: u32, values: array<vec3<u32>, 2> }
            struct Compact { @size(32) tag: u32, tail: vec3<u32> }
            @group(0) @binding(0) var<storage, read> in_item: Item;
            @group(0) @binding(1) var<storage, read> in_compact: Compact;
            @group(0) @binding(2) var<storage, read> idx: u32;
            var<workgroup> wg_items: array<Item, 4>;
            var<workgroup> wg_compacts: array<Compact, 4>;
            @compute @workgroup_size(1) fn main() {
                wg_items[idx] = in_item;
                wg_compacts[idx] = in_compact;
            }
            "#,
            false,
        ),
        (
            "implicit_to_explicit_load",
            r#"
            struct Item { @size(32) tag: u32, values: array<vec3<u32>, 2> }
            struct Compact { @size(32) tag: u32, tail: vec3<u32> }
            @group(0) @binding(0) var<storage, read_write> out_item: Item;
            @group(0) @binding(1) var<storage, read_write> out_compact: Compact;
            @group(0) @binding(2) var<storage, read> idx: u32;
            var<workgroup> wg_items: array<Item, 4>;
            var<workgroup> wg_compacts: array<Compact, 4>;
            var<workgroup> wg_mats: array<mat3x3<f32>, 4>;
            @compute @workgroup_size(1) fn main() {
                out_item = wg_items[idx];
                out_compact = wg_compacts[idx];
                let col = wg_mats[idx][idx];
                wg_mats[idx][0] = col;
            }
            "#,
            true,
        ),
    ] {
        let (module, info) = parse_and_validate(wgsl);
        for policy in [
            BoundsCheckPolicy::Restrict,
            BoundsCheckPolicy::ReadZeroSkipWrite,
        ] {
            for (version, environment) in REGIME_TARGETS {
                let options = spv::Options {
                    lang_version: version,
                    zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                    bounds_check_policies: BoundsCheckPolicies {
                        index: policy,
                        buffer: policy,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let words = write_and_validate(
                    &module,
                    &info,
                    &options,
                    None,
                    environment,
                    &format!("{policy:?} OOB {label} {version:?}"),
                );
                if policy == BoundsCheckPolicy::ReadZeroSkipWrite {
                    use rspirv::dr::Operand;
                    use rspirv::spirv::{Op, StorageClass};

                    let binary = rspirv::dr::load_words(words).unwrap();
                    let decorated_types = explicit_layout_types(&binary);
                    let composites = composite_types(&binary);
                    let mut wg_vars = naga::FastHashSet::default();
                    for inst in &binary.types_global_values {
                        if is_load && inst.class.opcode == Op::ConstantNull {
                            let ty = inst.result_type.unwrap();
                            if composites.contains(&ty) {
                                assert!(
                                    decorated_types.contains(&ty),
                                    "{label} {version:?}: OOB zero-branch emitted implicit OpConstantNull %{ty}"
                                );
                            }
                        }
                        if inst.class.opcode == Op::Variable
                            && inst.operands.first()
                                == Some(&Operand::StorageClass(StorageClass::Workgroup))
                        {
                            wg_vars.insert(inst.result_id.unwrap());
                        }
                    }

                    let entry_id = entry_point_id(&binary);
                    let func = binary
                        .functions
                        .iter()
                        .find(|f| f.def.as_ref().and_then(|d| d.result_id) == Some(entry_id))
                        .unwrap();
                    let mut in_bounds_labels = naga::FastHashSet::default();
                    let mut false_labels = naga::FastHashSet::default();
                    for block in &func.blocks {
                        if let Some(last) = block.instructions.last() {
                            if let (
                                Op::BranchConditional,
                                &[_, Operand::IdRef(t), Operand::IdRef(f), ..],
                            ) = (last.class.opcode, last.operands.as_slice())
                            {
                                in_bounds_labels.insert(t);
                                false_labels.insert(f);
                            }
                        }
                    }
                    assert!(in_bounds_labels.is_disjoint(&false_labels));

                    let mut conv_count = 0usize;
                    let mut wg_ptrs = naga::FastHashSet::default();
                    for block in &func.blocks {
                        let block_id = block.label.as_ref().unwrap().result_id.unwrap();
                        for inst in &block.instructions {
                            match (inst.class.opcode, inst.operands.as_slice()) {
                                (
                                    Op::CopyLogical | Op::FunctionCall | Op::CompositeConstruct,
                                    _,
                                ) => {
                                    conv_count += 1;
                                    assert!(
                                        in_bounds_labels.contains(&block_id),
                                        "{label} {version:?}: {:?} leaked outside in-bounds block into %{block_id}",
                                        inst.class.opcode
                                    );
                                }
                                (Op::AccessChain, &[Operand::IdRef(base), ..])
                                    if wg_vars.contains(&base) =>
                                {
                                    assert!(
                                        in_bounds_labels.contains(&block_id),
                                        "{label} {version:?}: Workgroup OpAccessChain leaked into %{block_id}"
                                    );
                                    wg_ptrs.insert(inst.result_id.unwrap());
                                }
                                (Op::Load, &[Operand::IdRef(ptr), ..])
                                    if is_load && wg_ptrs.contains(&ptr) =>
                                {
                                    assert!(
                                        in_bounds_labels.contains(&block_id),
                                        "{label} {version:?}: Workgroup OpLoad leaked into %{block_id}"
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    assert!(
                        conv_count >= 2,
                        "{label} {version:?}: expected >= 2 conversions"
                    );
                    assert_eq!(
                        count_opcode(&binary, Op::CompositeConstruct),
                        1,
                        "{label} {version:?}"
                    );
                    let expected_copy_fns = if version >= (1, 4) { (1, 0) } else { (0, 1) };
                    assert_eq!(
                        (
                            count_opcode(&binary, Op::CopyLogical),
                            count_opcode(&binary, Op::FunctionCall),
                        ),
                        expected_copy_fns,
                        "{label} {version:?}"
                    );
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn nested_uniform_matcx2_and_workgroup_uniform_load_aggregates() {
    validate_layouts(
        r#"
        struct Inner {
            vectors: array<vec3<f32>, 2>,
            matrix: mat2x2<f32>,
        }
        struct Outer {
            @size(16) count: u32,
            inner: Inner,
        }
        struct Compact {
            @size(32) tag: u32,
            tail: vec3<f32>,
        }
        @group(0) @binding(0) var<uniform> input: Outer;
        @group(0) @binding(1) var<storage, read_write> output: Outer;
        var<workgroup> scratch: Outer;
        var<workgroup> wg_compact: Compact;
        var<workgroup> wg_vecs: array<vec3<f32>, 2>;
        var<private> cached: Outer;
        @compute @workgroup_size(1) fn main(@builtin(workgroup_id) group: vec3<u32>) {
            let column = group.x % 2u;
            scratch = input;
            scratch.inner.matrix[column] = input.inner.matrix[column];
            wg_compact = Compact(input.count, input.inner.vectors[0]);
            wg_vecs = input.inner.vectors;
            cached = workgroupUniformLoad(&scratch);
            let uni_compact = workgroupUniformLoad(&wg_compact);
            let uni_vecs = workgroupUniformLoad(&wg_vecs);
            var local = cached;
            local.count += uni_compact.tag;
            local.inner.vectors[0] += uni_compact.tail + uni_vecs[1];
            output = local;
        }
        "#,
    );

    let (rzsw_mod, rzsw_info) = parse_and_validate(
        r#"
        struct Item { @size(32) tag: u32, tail: vec3<u32> }
        @group(0) @binding(0) var<uniform> uniform_idx: u32;
        @group(0) @binding(1) var<storage, read_write> output: Item;
        var<workgroup> wg_arr: array<Item, 4>;
        @compute @workgroup_size(4)
        fn main(@builtin(local_invocation_index) lane: u32) {
            wg_arr[lane] = Item(lane + 1u, vec3<u32>(lane));
            let loaded = workgroupUniformLoad(&wg_arr[uniform_idx]);
            if lane == 0u {
                output = loaded;
            }
        }
        "#,
    );
    for (version, environment) in [((1, 3), "vulkan1.1"), ((1, 5), "vulkan1.2")] {
        let _ = write_and_validate(
            &rzsw_mod,
            &rzsw_info,
            &spv::Options {
                lang_version: version,
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                bounds_check_policies: naga::proc::BoundsCheckPolicies {
                    index: naga::proc::BoundsCheckPolicy::ReadZeroSkipWrite,
                    ..Default::default()
                },
                ..Default::default()
            },
            None,
            environment,
            &format!("workgroupUniformLoad RZSW {version:?}"),
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn multi_use_implicit_load_preserves_canonical_type_for_other_uses() {
    validate_layouts(
        r#"
        struct Item {
            @size(32) tag: u32,
            values: array<vec3<u32>, 2>,
        }
        struct Wrapper {
            item: Item,
            extra: u32,
        }
        @group(0) @binding(0) var<storage, read_write> out_buf: array<Item, 2>;
        @group(0) @binding(1) var<storage, read_write> out_item: Item;
        var<workgroup> wg_src: array<Item, 2>;
        var<workgroup> wg_dst: array<Item, 2>;
        var<workgroup> wg_item_src: Item;
        var<workgroup> wg_item_dst: Item;
        @compute @workgroup_size(1) fn main() {
            let shared_copy = wg_src;
            wg_dst = shared_copy;
            out_buf = shared_copy;
            wg_item_dst = Wrapper(wg_item_src, 1u).item;
            out_item = wg_item_dst;
        }
        "#,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn private_and_function_preserve_explicit_layout_until_spirv_1_5() {
    use rspirv::spirv::Op;

    let (module, info) = parse_and_validate(
        r#"
        struct Item {
            @size(32) tag: u32,
            values: array<vec3<u32>, 2>,
        }
        @group(0) @binding(0) var<storage, read> input: array<Item, 2>;
        @group(0) @binding(1) var<storage, read_write> output: array<Item, 2>;
        var<workgroup> wg_buf: array<Item, 2>;
        var<private> priv_buf: array<Item, 2>;
        @compute @workgroup_size(1) fn main() {
            wg_buf[0].tag = 1u;
            priv_buf = input;
            var local_buf = priv_buf;
            local_buf[0].tag += wg_buf[0].tag;
            output = local_buf;
        }
        "#,
    );
    for (version, env, expected_copies) in [
        ((1, 4), "vulkan1.1spv1.4", 0usize),
        ((1, 5), "vulkan1.2", 2usize),
    ] {
        let words = write_and_validate(
            &module,
            &info,
            &spv::Options {
                lang_version: version,
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                ..Default::default()
            },
            None,
            env,
            &format!("private/function boundary {version:?}"),
        );
        let binary = rspirv::dr::load_words(words).unwrap();
        assert_eq!(count_opcode(&binary, Op::CopyLogical), expected_copies);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn constant_store_to_implicit_memory_folds_without_runtime_conversion() {
    use rspirv::spirv::Op;

    let (module, info) = parse_and_validate(
        r#"
        struct Item {
            @size(32) tag: u32,
            values: array<vec3<f32>, 2>,
            matrix: mat2x2<f32>,
        }
        const FIRST = Item(
            7u,
            array(vec3(1.0, 2.0, 3.0), vec3(4.0, 5.0, 6.0)),
            mat2x2(vec2(7.0, 8.0), vec2(9.0, 10.0)),
        );
        const SECOND = Item(
            11u,
            array(vec3(21.0, 22.0, 23.0), vec3(24.0, 25.0, 26.0)),
            mat2x2(vec2(27.0, 28.0), vec2(29.0, 30.0)),
        );
        struct Outer {
            head: u32,
            inner: Item,
        }
        const PAIR = array<Item, 2>(FIRST, SECOND);
        const OUTER = Outer(9u, FIRST);
        var<workgroup> scratch: Item;
        var<workgroup> scratch_pair: array<Item, 2>;
        var<workgroup> scratch_outer: Outer;
        var<private> cached: Item;
        var<private> cached_pair: array<Item, 2>;
        var<private> cached_outer: Outer;
        @group(0) @binding(0) var<storage, read_write> output: u32;
        @compute @workgroup_size(1) fn main() {
            scratch = Item();
            cached = Item();
            var local: Item = Item();
            var local_pair: array<Item, 2> = array<Item, 2>();
            var local_outer: Outer = Outer();
            scratch = FIRST;
            cached = FIRST;
            local = FIRST;
            scratch_pair = PAIR;
            cached_pair = PAIR;
            local_pair = PAIR;
            scratch_outer = OUTER;
            cached_outer = OUTER;
            local_outer = OUTER;
            output = scratch.tag + cached.tag + local.tag
                + scratch_pair[1].tag + cached_pair[1].tag + local_pair[1].tag
                + scratch_outer.head + cached_outer.inner.tag + local_outer.inner.tag;
        }
        "#,
    );

    for (version, environment) in REGIME_TARGETS {
        let words = write_and_validate(
            &module,
            &info,
            &spv::Options {
                lang_version: version,
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                ..Default::default()
            },
            None,
            environment,
            &format!("constant store folding, SPIR-V {version:?}"),
        );
        let binary = rspirv::dr::load_words(words).unwrap();
        assert_eq!(count_opcode(&binary, Op::CopyLogical), 0);
        assert_eq!(count_opcode(&binary, Op::FunctionCall), 0);
    }

    const ALIAS_PREAMBLE: &str = r#"
        alias ArrA = array<u32, 4>;
        alias OuterA = array<array<u32, 2>, 2>;
        const C_ARR = array<u32, 4>(1u, 2u, 3u, 4u);
        const C_OUTER = OuterA(array<u32, 2>(), array<u32, 2>(5u, 6u));
    "#;
    let (wg_alias_mod, wg_alias_info) = parse_and_validate(
        &[
            ALIAS_PREAMBLE,
            r#"
        alias ArrOnlyNamed = array<u32, 3>;
        const C_ONLY_NAMED = array<u32, 3>(7u, 8u, 9u);
        var<workgroup> wg_named: ArrA;
        var<workgroup> wg_anon: array<u32, 4>;
        var<workgroup> wg_only_named: ArrOnlyNamed;
        var<workgroup> wgo_named: OuterA;
        var<workgroup> wgo_anon: array<array<u32, 2>, 2>;
        @group(0) @binding(0) var<storage, read_write> out_sum: u32;
        @compute @workgroup_size(1) fn main() {
            wg_named = C_ARR;
            wg_anon = C_ARR;
            wg_only_named = C_ONLY_NAMED;
            wgo_named = C_OUTER;
            wgo_anon = C_OUTER;
            out_sum = wg_named[3] + wg_anon[0] + wg_only_named[2] + wgo_named[1][1] + wgo_anon[0][0];
        }
        "#,
        ]
        .concat(),
    );
    for (version, environment) in REGIME_TARGETS {
        let words = write_and_validate(
            &wg_alias_mod,
            &wg_alias_info,
            &spv::Options {
                lang_version: version,
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                ..Default::default()
            },
            None,
            environment,
            &format!("workgroup alias constant folding {version:?}"),
        );
        let binary = rspirv::dr::load_words(words).unwrap();
        assert_eq!(count_opcode(&binary, Op::CopyLogical), 0);
        assert_eq!(count_opcode(&binary, Op::FunctionCall), 0);
    }

    let (pf_alias_mod, pf_alias_info) = parse_and_validate(
        &[
            ALIAS_PREAMBLE,
            r#"
        var<private> p_named: ArrA = C_ARR;
        var<private> p_anon: array<u32, 4> = C_ARR;
        var<private> po_named: OuterA = C_OUTER;
        var<private> po_anon: array<array<u32, 2>, 2> = C_OUTER;
        @group(0) @binding(0) var<storage, read_write> out_sum: u32;
        @compute @workgroup_size(1) fn main() {
            var f_named: ArrA = C_ARR;
            var f_anon: array<u32, 4> = C_ARR;
            var f_outer_named: OuterA = C_OUTER;
            var f_outer_anon: array<array<u32, 2>, 2> = C_OUTER;
            p_named = C_ARR;
            p_anon = C_ARR;
            po_named = C_OUTER;
            po_anon = C_OUTER;
            out_sum = p_named[0] + p_anon[1] + po_named[1][0] + po_anon[0][1]
                + f_named[2] + f_anon[3] + f_outer_named[1][1] + f_outer_anon[0][0];
        }
        "#,
        ]
        .concat(),
    );
    let words = write_and_validate(
        &pf_alias_mod,
        &pf_alias_info,
        &spv::Options {
            lang_version: (1, 5),
            ..Default::default()
        },
        None,
        "vulkan1.2",
        "private/function alias constant folding (1, 5)",
    );
    let binary = rspirv::dr::load_words(words).unwrap();
    assert_eq!(count_opcode(&binary, Op::CopyLogical), 0);
    assert_eq!(count_opcode(&binary, Op::FunctionCall), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn pre_1_5_layout_helpers_pass_pointers_and_delegate_large_struct_elements() {
    use core::fmt::Write as _;
    use rspirv::spirv::Op;

    // 1. Pre-1.4 pointer-based conversion helpers reuse `Function::layout_temporaries`.
    let (module, info) = parse_and_validate(
        r#"
        struct Item {
            @size(32) tag: u32,
            values: array<vec3<u32>, 2>,
            matrix: mat3x3<f32>,
        }
        alias VecArray = array<vec3<f32>, 4>;
        alias ItemArray = array<Item, 3>;
        @group(0) @binding(0) var<storage, read> in_vecs: VecArray;
        @group(0) @binding(1) var<storage, read_write> out_vecs: VecArray;
        @group(0) @binding(2) var<storage, read> in_items: ItemArray;
        @group(0) @binding(3) var<storage, read_write> out_items: ItemArray;
        var<workgroup> wg_vecs: VecArray;
        var<workgroup> wg_items: ItemArray;

        @compute @workgroup_size(1)
        fn main() {
            wg_vecs = in_vecs;
            out_vecs = wg_vecs;
            wg_items = in_items;
            out_items = wg_items;
        }
        "#,
    );
    let options_10 = spv::Options {
        lang_version: (1, 0),
        zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
        ..Default::default()
    };
    let words = write_and_validate(
        &module,
        &info,
        &options_10,
        None,
        "vulkan1.0",
        "pre-1.4 helpers",
    );
    let binary = rspirv::dr::load_words(words).unwrap();
    assert_eq!(count_opcode(&binary, Op::Phi), 0);
    {
        use rspirv::dr::Operand;
        use rspirv::spirv::StorageClass;

        let void_ty = binary
            .types_global_values
            .iter()
            .find(|i| i.class.opcode == Op::TypeVoid)
            .and_then(|i| i.result_id)
            .unwrap();
        let fn_ptr_types: naga::FastHashSet<u32> = binary
            .types_global_values
            .iter()
            .filter(|i| {
                i.class.opcode == Op::TypePointer
                    && i.operands.first() == Some(&Operand::StorageClass(StorageClass::Function))
            })
            .filter_map(|i| i.result_id)
            .collect();
        let entry_id = entry_point_id(&binary);
        let mut helper_count = 0usize;
        for func in &binary.functions {
            let def = func.def.as_ref().unwrap();
            if def.result_id == Some(entry_id) {
                let entry_vars = func.blocks[0]
                    .instructions
                    .iter()
                    .filter(|i| i.class.opcode == Op::Variable)
                    .count();
                assert_eq!(
                    entry_vars, 4,
                    "expected 4 reused layout_temporaries in main, got {entry_vars}"
                );
            } else {
                helper_count += 1;
                assert_eq!(
                    def.result_type,
                    Some(void_ty),
                    "layout helper must return void (#10621)"
                );
                let [ref src_param_inst, ref dst_param_inst] = *func.parameters else {
                    panic!(
                        "layout helper must take (src_ptr, dst_ptr), got {} params",
                        func.parameters.len()
                    );
                };
                for param in [src_param_inst, dst_param_inst] {
                    let param_ty = param.result_type.unwrap();
                    assert!(
                        fn_ptr_types.contains(&param_ty),
                        "layout helper parameter type %{param_ty} must be OpTypePointer Function (#10621)"
                    );
                }
                let src_param = src_param_inst.result_id.unwrap();
                let dst_param = dst_param_inst.result_id.unwrap();
                let mut src_chains = naga::FastHashSet::default();
                let mut dst_chains = naga::FastHashSet::default();
                for inst in func.blocks.iter().flat_map(|b| &b.instructions) {
                    if inst.class.opcode == Op::AccessChain {
                        let chain_id = inst.result_id.unwrap();
                        match inst.operands.first() {
                            Some(&Operand::IdRef(base)) if base == src_param => {
                                src_chains.insert(chain_id);
                            }
                            Some(&Operand::IdRef(base)) if base == dst_param => {
                                dst_chains.insert(chain_id);
                            }
                            _ => {}
                        }
                    }
                }
                assert!(!src_chains.is_empty() && !dst_chains.is_empty());
                let mut loads = 0usize;
                let mut stores = 0usize;
                for inst in func.blocks.iter().flat_map(|b| &b.instructions) {
                    match (inst.class.opcode, inst.operands.first()) {
                        (Op::Load, Some(&Operand::IdRef(ptr)))
                            if src_chains.contains(&ptr) || dst_chains.contains(&ptr) =>
                        {
                            assert!(src_chains.contains(&ptr));
                            loads += 1;
                        }
                        (Op::Store, Some(&Operand::IdRef(ptr)))
                            if src_chains.contains(&ptr) || dst_chains.contains(&ptr) =>
                        {
                            assert!(dst_chains.contains(&ptr));
                            stores += 1;
                        }
                        _ => {}
                    }
                }
                assert!(loads > 0 && stores > 0);
            }
        }
        assert!(helper_count >= 4);
    }

    // 2. Multi-dimensional arrays of >64-step structs peel array loops inline and delegate
    //    `BigElem` without staging whole-array `Function` temporaries inside helpers.
    let mut members = String::from("    @size(16) f0: u32,\n");
    for i in 1..65 {
        writeln!(members, "    f{i}: u32,").unwrap();
    }
    let nested_source = format!(
        r#"
        struct BigElem {{
{members}        }}
        struct Stage {{
            @size(16) header: u32,
            items: array<array<BigElem, 2>, 2>,
        }}
        alias Grid = array<array<BigElem, 4>, 2>;
        @group(0) @binding(0) var<storage, read> in_stage: Stage;
        @group(0) @binding(1) var<storage, read_write> out_stage: Stage;
        @group(0) @binding(2) var<storage, read> in_grid: Grid;
        @group(0) @binding(3) var<storage, read_write> out_grid: Grid;
        var<workgroup> wg_stage: Stage;
        var<workgroup> wg_grid: Grid;
        @compute @workgroup_size(1) fn main() {{
            wg_stage = in_stage;
            out_stage = wg_stage;
            wg_grid = in_grid;
            out_grid = wg_grid;
        }}
        "#
    );
    let (nested_mod, nested_info) = parse_and_validate(&nested_source);
    let nested_words = write_and_validate(
        &nested_mod,
        &nested_info,
        &options_10,
        None,
        "vulkan1.0",
        "pre-1.4 nested array peeling of 65-field structs",
    );
    let nested_bin = rspirv::dr::load_words(nested_words).unwrap();
    assert_eq!(count_opcode(&nested_bin, Op::Phi), 0);
    assert!(count_opcode(&nested_bin, Op::LoopMerge) >= 8);
    {
        use rspirv::dr::Operand;
        use rspirv::spirv::StorageClass;

        let array_types: naga::FastHashSet<u32> = nested_bin
            .types_global_values
            .iter()
            .filter(|i| i.class.opcode == Op::TypeArray)
            .filter_map(|i| i.result_id)
            .collect();
        let pointees = pointer_pointee_map(&nested_bin);
        let entry_id = entry_point_id(&nested_bin);
        let mut helper_inner_calls = 0usize;
        let mut helper_callees = naga::FastHashSet::default();
        for func in &nested_bin.functions {
            if func.def.as_ref().and_then(|d| d.result_id) == Some(entry_id) {
                continue;
            }
            for inst in func.blocks.iter().flat_map(|b| &b.instructions) {
                if inst.class.opcode == Op::Variable
                    && inst.operands.first() == Some(&Operand::StorageClass(StorageClass::Function))
                {
                    let pointee = pointees[&inst.result_type.unwrap()];
                    assert!(
                        !array_types.contains(&pointee),
                        "helper staged whole-array Function temporary %{pointee} instead of peeling inline"
                    );
                }
                if let (Op::FunctionCall, Some(&Operand::IdRef(callee))) =
                    (inst.class.opcode, inst.operands.first())
                {
                    helper_inner_calls += 1;
                    helper_callees.insert(callee);
                }
            }
        }
        assert!(helper_inner_calls >= 4);
        assert_eq!(helper_callees.len(), 2);
    }

    // 3. Wide struct fanout (`16 x Mid60` where `MAX_INLINE_LAYOUT_STEPS - 16 == 48 < 60`)
    //    uses cached `*Function` sub-helpers rather than `OpCopyLogical` on SPIR-V 1.4.
    let mut mid_fields = String::from("    @size(16) f0: u32,\n");
    for i in 1..60 {
        writeln!(mid_fields, "    f{i}: u32,").unwrap();
    }
    let mut fanout_fields = String::new();
    for i in 0..16 {
        writeln!(fanout_fields, "    m{i}: Mid60,").unwrap();
    }
    let fanout_source = format!(
        r#"
        struct Mid60 {{
{mid_fields}        }}
        struct WideFanout {{
{fanout_fields}        }}
        @group(0) @binding(0) var<storage, read> in_fan: WideFanout;
        @group(0) @binding(1) var<storage, read_write> out_fan: WideFanout;
        var<workgroup> wg_fan: WideFanout;
        @compute @workgroup_size(1) fn main() {{
            wg_fan = in_fan;
            out_fan = wg_fan;
        }}
        "#
    );
    let (fan_mod, fan_info) = parse_and_validate(&fanout_source);
    let fan_words = write_and_validate(
        &fan_mod,
        &fan_info,
        &spv::Options {
            lang_version: (1, 4),
            zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
            ..Default::default()
        },
        None,
        "vulkan1.1spv1.4",
        "SPIR-V 1.4 wide struct fanout helper delegation",
    );
    assert!(
        fan_words.len() < 8000,
        "expected delegated sub-helpers (< 8000 words vs ~36000 inline), got {}",
        fan_words.len()
    );
    let fan_bin = rspirv::dr::load_words(fan_words).unwrap();
    assert_eq!(count_opcode(&fan_bin, Op::CopyLogical), 0);
    assert!(fan_bin.functions.len() >= 5);
    assert!(count_opcode(&fan_bin, Op::FunctionCall) > 2);

    // 4. Exhausting `MAX_INLINE_ARRAY_PEELS = 16` (`peel_budget == 0`) stages remaining
    //    `array<u32, 2>` fields via delegated `*Function` sub-helpers.
    let mut peel_fields = String::from("    @size(16) f0: u32,\n");
    for i in 1..64 {
        writeln!(peel_fields, "    f{i}: u32,").unwrap();
    }
    for i in 0..20 {
        writeln!(peel_fields, "    a{i}: array<u32, 2>,").unwrap();
    }
    let (peel_mod, peel_info) = parse_and_validate(&format!(
        "struct PeelCase {{\n{peel_fields}}}\n@group(0) @binding(0) var<storage, read> input: PeelCase;\nvar<workgroup> scratch: PeelCase;\n@compute @workgroup_size(1) fn main() {{ scratch = input; }}"
    ));
    let peel_words = write_and_validate(
        &peel_mod,
        &peel_info,
        &options_10,
        None,
        "vulkan1.0",
        "pre-1.4 peel_budget exhaustion",
    );
    let peel_bin = rspirv::dr::load_words(peel_words).unwrap();
    assert_eq!(peel_bin.functions.len(), 3);
    assert_eq!(count_opcode(&peel_bin, Op::FunctionCall), 5);
    assert_eq!(count_opcode(&peel_bin, Op::LoopMerge), 17);
}

#[test]
#[cfg_attr(miri, ignore)]
fn array_free_struct_transfers_inline_without_copy_logical_or_helpers() {
    use core::fmt::Write as _;
    use rspirv::spirv::Op;

    let mut fields64 = String::from("    @size(16) f0: u32,\n");
    for i in 1..64 {
        writeln!(fields64, "    f{i}: u32,").unwrap();
    }
    let s64 = format!(
        "struct S64 {{\n{fields64}}}\n@group(0) @binding(0) var<storage, read> input: S64;\n@group(0) @binding(1) var<storage, read_write> output: S64;\nvar<workgroup> scratch: S64;\n@compute @workgroup_size(1) fn main() {{ scratch = input; output = scratch; }}"
    );
    let nested = r#"
        struct Inner {
            @size(32) count: u32,
            vector: vec3<f32>,
            matrix: mat3x3<f32>,
        }
        struct Outer {
            @align(32) header: vec2<u32>,
            inner: Inner,
            tail: u32,
        }
        @group(0) @binding(0) var<storage, read> input: Outer;
        @group(0) @binding(1) var<storage, read_write> output: Outer;
        var<workgroup> scratch: Outer;
        var<private> cached: Outer;

        @compute @workgroup_size(1)
        fn main() {
            scratch = input;
            cached = scratch;
            var local = cached;
            output = local;
        }
    "#;

    for source in [nested, s64.as_str()] {
        let (module, info) = parse_and_validate(source);
        for (version, environment) in REGIME_TARGETS {
            let words = write_and_validate(
                &module,
                &info,
                &spv::Options {
                    lang_version: version,
                    zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                    ..Default::default()
                },
                None,
                environment,
                &format!("array-free inline struct transfer, SPIR-V {version:?}"),
            );
            let binary = rspirv::dr::load_words(words).unwrap();
            assert_eq!(binary.functions.len(), 1, "SPIR-V {version:?}");
            assert_eq!(
                count_opcode(&binary, Op::CopyLogical),
                0,
                "SPIR-V {version:?}"
            );
            assert_eq!(
                count_opcode(&binary, Op::FunctionCall),
                0,
                "SPIR-V {version:?}"
            );
            assert!(count_opcode(&binary, Op::CompositeExtract) > 0);
            assert!(count_opcode(&binary, Op::CompositeConstruct) > 0);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn deep_diamond_struct_transfers_have_bounded_code_size() {
    let build_diamond = |depth: usize| {
        use core::fmt::Write as _;

        let mut source = String::from("struct Item0 { @size(16) tag: u32, val: u32 }\n");
        for level in 1..=depth {
            let prev = level - 1;
            let _ = writeln!(
                source,
                "struct Item{level} {{ first: Item{prev}, second: Item{prev} }}"
            );
        }
        let _ = write!(
            source,
            r#"
            @group(0) @binding(0) var<storage, read> input: Item{depth};
            @group(0) @binding(1) var<storage, read_write> output: Item{depth};
            var<workgroup> scratch: Item{depth};
            @compute @workgroup_size(1) fn main() {{
                scratch = input;
                output = scratch;
            }}
            "#
        );
        source
    };

    let (module_8, info_8) = parse_and_validate(&build_diamond(8));
    let (module_9, info_9) = parse_and_validate(&build_diamond(9));
    for (version, environment) in REGIME_TARGETS {
        let options = spv::Options {
            lang_version: version,
            zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
            ..Default::default()
        };
        let words_8 = write_and_validate(
            &module_8,
            &info_8,
            &options,
            None,
            environment,
            &format!("diamond struct depth 8, SPIR-V {version:?}"),
        );
        let words_9 = write_and_validate(
            &module_9,
            &info_9,
            &options,
            None,
            environment,
            &format!("diamond struct depth 9, SPIR-V {version:?}"),
        );
        let word_limit = if version >= (1, 5) { 1000 } else { 6000 };
        assert!(words_8.len() < word_limit);
        assert!(words_9.len().saturating_sub(words_8.len()) < 500);
        let binary_8 = rspirv::dr::load_words(words_8).unwrap();
        let expected_copy_logical = if version < (1, 5) { 0 } else { 2 };
        assert_eq!(
            count_opcode(&binary_8, rspirv::spirv::Op::CopyLogical),
            expected_copy_logical
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn single_entry_point_compilation_preserves_implicit_pointer_types() {
    let (multi_mod, multi_info) = parse_and_validate(
        r#"
        struct Alpha { @size(32) a: u32, items: array<vec3<u32>, 2> }
        struct Beta { @size(32) b: vec2<f32>, items: array<vec3<f32>, 3> }
        @group(0) @binding(0) var<storage, read_write> buf_a: Alpha;
        @group(0) @binding(1) var<storage, read_write> buf_b: Beta;
        var<workgroup> wg_a: Alpha;
        var<workgroup> wg_b: Beta;

        fn ptr_helper(p: ptr<private, Alpha>, f: ptr<function, Beta>) -> f32 {
            return select(0.0, (*f).b.x, (*p).a > 0u);
        }

        @compute @workgroup_size(1) fn ep_alpha() { wg_a = buf_a; buf_a = wg_a; }
        @compute @workgroup_size(1) fn ep_beta() { wg_b = buf_b; buf_b = wg_b; }
        @vertex fn ep_vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
        "#,
    );
    let check_implicit_pointers =
        |words: &[u32], version: (u8, u8), min_composite_ptrs: Option<usize>, ctx: &str| {
            let binary = rspirv::dr::load_words(words).unwrap();
            let explicit = explicit_layout_types(&binary);
            let composites = composite_types(&binary);
            let mut composite_ptrs = 0usize;
            for inst in &binary.types_global_values {
                if let (
                    rspirv::spirv::Op::TypePointer,
                    &[rspirv::dr::Operand::StorageClass(sc), rspirv::dr::Operand::IdRef(pointee)],
                ) = (inst.class.opcode, inst.operands.as_slice())
                {
                    if sc == rspirv::spirv::StorageClass::Workgroup
                        || (version >= (1, 5)
                            && matches!(
                                sc,
                                rspirv::spirv::StorageClass::Private
                                    | rspirv::spirv::StorageClass::Function
                            ))
                    {
                        assert!(
                            !type_transitively_has_explicit_layout(&binary, &explicit, pointee),
                            "{ctx}: {sc:?} OpTypePointer points to explicit type %{pointee}"
                        );
                        if composites.contains(&pointee) {
                            composite_ptrs += 1;
                        }
                    }
                }
            }
            match min_composite_ptrs {
                Some(min) => assert!(composite_ptrs >= min, "{ctx}: got {composite_ptrs}"),
                None => assert_eq!(composite_ptrs, 0, "{ctx}"),
            }
        };
    for (version, environment) in [((1, 0), "vulkan1.0"), ((1, 5), "vulkan1.2")] {
        for (stage, ep) in [
            (naga::ShaderStage::Compute, "ep_alpha"),
            (naga::ShaderStage::Compute, "ep_beta"),
            (naga::ShaderStage::Vertex, "ep_vs"),
        ] {
            let ctx = format!("multi-EP {ep} {version:?}");
            let words = write_and_validate(
                &multi_mod,
                &multi_info,
                &spv::Options {
                    lang_version: version,
                    ..Default::default()
                },
                Some(&spv::PipelineOptions {
                    shader_stage: stage,
                    entry_point: ep.into(),
                }),
                environment,
                &ctx,
            );
            let min_ptrs = if version == (1, 0) && ep == "ep_vs" {
                None
            } else {
                Some(1)
            };
            check_implicit_pointers(&words, version, min_ptrs, &ctx);
        }
    }
    // Frontends such as the SPIR-V reader materialize explicit `TypeInner::Pointer` entries in
    // `Module::types`; ensure single-entry-point compilation still maps `WorkGroup` pointer
    // types in `Module::types` to implicit pointee types even when the selected entry point
    // does not reference the `WorkGroup` globals.
    {
        let mut ptr_mod = multi_mod.clone();
        let alpha_ty = ptr_mod
            .global_variables
            .iter()
            .find(|(_, gv)| gv.name.as_deref() == Some("wg_a"))
            .unwrap()
            .1
            .ty;
        ptr_mod.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Pointer {
                    base: alpha_ty,
                    space: naga::AddressSpace::WorkGroup,
                },
            },
            naga::Span::UNDEFINED,
        );
        let ptr_info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&ptr_mod)
            .unwrap();
        let ctx = "explicit WorkGroup TypeInner::Pointer multi-EP ep_vs (1, 0)";
        let words = write_and_validate(
            &ptr_mod,
            &ptr_info,
            &spv::Options {
                lang_version: (1, 0),
                ..Default::default()
            },
            Some(&spv::PipelineOptions {
                shader_stage: naga::ShaderStage::Vertex,
                entry_point: "ep_vs".into(),
            }),
            "vulkan1.0",
            ctx,
        );
        check_implicit_pointers(&words, (1, 0), Some(1), ctx);
    }

    // Uncompacted dead pointer expressions (`ref_count > 0`, `ep_info[wg].is_empty()`, e.g.
    // `glsl-in` code after `return;`) must not emit explicit-layout `Workgroup` pointers.
    let (mut dead_mod, _) = parse_and_validate(
        "struct S { @size(16) a: u32, b: u32 } var<workgroup> wg: S; @compute @workgroup_size(1) fn main() {}",
    );
    let (wg_handle, _) = dead_mod.global_variables.iter().next().unwrap();
    {
        let ep_fn = &mut dead_mod.entry_points[0].function;
        let g = ep_fn.expressions.append(
            naga::Expression::GlobalVariable(wg_handle),
            naga::Span::UNDEFINED,
        );
        let _ = ep_fn.expressions.append(
            naga::Expression::AccessIndex { base: g, index: 0 },
            naga::Span::UNDEFINED,
        );
    }
    let dead_info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&dead_mod)
        .unwrap();
    assert!(dead_info.get_entry_point(0)[wg_handle].is_empty());
    let dead_words = write_and_validate(
        &dead_mod,
        &dead_info,
        &spv::Options {
            lang_version: (1, 0),
            ..Default::default()
        },
        Some(&spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: "main".into(),
        }),
        "vulkan1.0",
        "uncompacted dead workgroup expression (1, 0)",
    );
    check_implicit_pointers(&dead_words, (1, 0), None, "dead workgroup expression");
}

#[test]
#[cfg_attr(miri, ignore)]
fn writer_reuse_resets_layout_caches() {
    let first_init = parse_and_validate(INITIALIZERS);
    let nested_const = parse_and_validate(
        r#"
        struct PlainInner { v: vec4<u32>, k: u32 }
        struct Outer { @size(32) pad: u32, inner: PlainInner }
        struct Rt { vals: array<u32> }
        const C_OUTER: Outer = Outer(9u, PlainInner(vec4<u32>(1u, 2u, 3u, 4u), 5u));
        var<private> priv_outer: Outer = C_OUTER;
        var<workgroup> wg_outer: Outer;
        @group(0) @binding(0) var<storage, read_write> out_outer: Outer;
        @group(0) @binding(1) var<storage, read> rt_buf: Rt;
        @compute @workgroup_size(1) fn main() {
            var fn_outer: Outer = C_OUTER;
            wg_outer = priv_outer;
            out_outer = wg_outer;
            out_outer.pad += fn_outer.inner.k + rt_buf.vals[0];
        }
        "#,
    );
    let scalar_only = parse_and_validate(
        r#"
        @group(0) @binding(0) var<storage, read_write> out_u32: u32;
        var<workgroup> wg_u32: u32;
        @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) lane: u32) {
            wg_u32 = lane + 1u;
            workgroupBarrier();
            out_u32 = wg_u32;
        }
        "#,
    );

    let mut writer = spv::Writer::new(&spv::Options::default()).unwrap();
    for (version, environment) in [((1, 5), "vulkan1.2"), ((1, 3), "vulkan1.1")] {
        writer
            .set_options(&spv::Options {
                lang_version: version,
                flags: spv::WriterFlags::DEBUG,
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                ..Default::default()
            })
            .unwrap();
        for (idx, pair) in [
            &first_init,
            &nested_const,
            &scalar_only,
            &nested_const,
            &first_init,
        ]
        .into_iter()
        .enumerate()
        {
            let mut words = Vec::new();
            writer
                .write(&pair.0, &pair.1, None, &None, &mut words)
                .unwrap();
            validate_words(
                &words,
                environment,
                &format!("writer reuse step {idx} {version:?}"),
            );
            if idx == 1 || idx == 3 {
                use rspirv::dr::Operand;
                use rspirv::spirv::Op;

                let binary = rspirv::dr::load_words(words).unwrap();
                let explicit = explicit_layout_types(&binary);
                let implicit_structs: Vec<u32> = binary
                    .types_global_values
                    .iter()
                    .filter(|i| i.class.opcode == Op::TypeStruct)
                    .filter_map(|i| i.result_id)
                    .filter(|id| !explicit.contains(id))
                    .collect();
                assert_eq!(
                    implicit_structs.len(),
                    2,
                    "step {idx} {version:?}: expected implicit clones for PlainInner and Outer"
                );
                let mut names = naga::FastHashMap::default();
                let mut member_names = naga::FastHashMap::default();
                for dbg in &binary.debug_names {
                    match (dbg.class.opcode, dbg.operands.as_slice()) {
                        (Op::Name, [Operand::IdRef(id), Operand::LiteralString(s)]) => {
                            names.insert(*id, s.as_str());
                        }
                        (
                            Op::MemberName,
                            [Operand::IdRef(id), Operand::LiteralBit32(m), Operand::LiteralString(s)],
                        ) => {
                            member_names.insert((*id, *m), s.as_str());
                        }
                        _ => {}
                    }
                }
                let mut seen = Vec::with_capacity(2);
                for id in implicit_structs {
                    let name = names.get(&id).copied();
                    match name {
                        Some("PlainInner") => {
                            assert_eq!(member_names.get(&(id, 0)), Some(&"v"));
                            assert_eq!(member_names.get(&(id, 1)), Some(&"k"));
                        }
                        Some("Outer") => {
                            assert_eq!(member_names.get(&(id, 0)), Some(&"pad"));
                            assert_eq!(member_names.get(&(id, 1)), Some(&"inner"));
                        }
                        other => panic!(
                            "step {idx} {version:?}: missing OpName on implicit struct %{id}: {other:?}"
                        ),
                    }
                    seen.push(name.unwrap());
                }
                seen.sort_unstable();
                assert_eq!(seen, ["Outer", "PlainInner"]);
            }
        }
    }
}
