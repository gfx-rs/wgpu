#![cfg(all(feature = "wgsl-in", spv_out))]

use naga::{
    back::spv,
    valid::{Capabilities, ValidationFlags, Validator},
};

use crate::validate_spirv_words as validate_words;

const TARGETS: [((u8, u8), &str); 5] = [
    ((1, 0), "vulkan1.0"),
    ((1, 3), "vulkan1.1"),
    ((1, 4), "vulkan1.1spv1.4"),
    ((1, 5), "vulkan1.2"),
    ((1, 6), "vulkan1.3"),
];

#[track_caller]
fn parse_and_validate(source: &str) -> (naga::Module, naga::valid::ModuleInfo) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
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
    let words = spv::write_vec(module, info, options, pipeline).unwrap();
    validate_words(&words, environment, context);
    words
}

#[track_caller]
fn validate_layouts(source: &str) {
    let (module, info) = parse_and_validate(source);
    for (version, environment) in TARGETS {
        for initialization in [
            spv::ZeroInitializeWorkgroupMemoryMode::None,
            spv::ZeroInitializeWorkgroupMemoryMode::Polyfill,
        ] {
            let options = spv::Options {
                lang_version: version,
                zero_initialize_workgroup_memory: initialization,
                ..Default::default()
            };
            let _ = write_and_validate(
                &module,
                &info,
                &options,
                None,
                environment,
                &format!("SPIR-V {version:?}, {initialization:?}\n{source}"),
            );
        }
    }
}

fn explicit_layout_types(binary: &rspirv::dr::Module) -> naga::FastHashSet<u32> {
    use rspirv::dr::Operand;
    use rspirv::spirv::{Decoration, Op};

    binary
        .annotations
        .iter()
        .filter(|inst| matches!(inst.class.opcode, Op::Decorate | Op::MemberDecorate))
        .filter(|inst| {
            inst.operands.iter().any(|op| {
                matches!(
                    *op,
                    Operand::Decoration(
                        Decoration::Offset | Decoration::ArrayStride | Decoration::MatrixStride
                    )
                )
            })
        })
        .filter_map(|inst| match inst.operands.first() {
            Some(&Operand::IdRef(id)) => Some(id),
            _ => None,
        })
        .collect()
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

fn type_transitively_has_explicit_layout(
    binary: &rspirv::dr::Module,
    explicit: &naga::FastHashSet<u32>,
    root_ty: u32,
) -> bool {
    use rspirv::dr::Operand;
    use rspirv::spirv::Op;

    let mut children_map: naga::FastHashMap<u32, Vec<u32>> = naga::FastHashMap::default();
    for inst in &binary.types_global_values {
        if matches!(inst.class.opcode, Op::TypeStruct | Op::TypeArray) {
            if let Some(res_id) = inst.result_id {
                let deps: Vec<u32> = inst
                    .operands
                    .iter()
                    .take(if inst.class.opcode == Op::TypeArray {
                        1
                    } else {
                        inst.operands.len()
                    })
                    .filter_map(|op| match *op {
                        Operand::IdRef(id) => Some(id),
                        _ => None,
                    })
                    .collect();
                children_map.insert(res_id, deps);
            }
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
        if let Some(children) = children_map.get(&ty) {
            stack.extend(children.iter().copied());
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

#[cfg(feature = "spv-in")]
#[track_caller]
fn roundtrip_spirv(
    words: &[u32],
    options: &spv::Options,
    environment: &str,
    context: &str,
) -> naga::Module {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let imported = naga::front::spv::parse_u8_slice(&bytes, &naga::front::spv::Options::default())
        .unwrap_or_else(|error| panic!("{context}: spv-in failed: {error:?}"));
    let imported_info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&imported)
        .unwrap_or_else(|error| panic!("{context}: validate failed: {error:?}"));
    let reexported = spv::write_vec(&imported, &imported_info, options, None).unwrap();
    validate_words(&reexported, environment, context);
    imported
}

#[test]
#[cfg(feature = "spv-in")]
#[cfg_attr(miri, ignore)]
fn implicit_aggregate_layouts_roundtrip_through_spirv_frontend() {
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
            let words = spv::write_vec(&module, &info, &options, None).unwrap();
            let target_env = if init_mode == spv::ZeroInitializeWorkgroupMemoryMode::Native {
                "vulkan1.3"
            } else {
                environment
            };
            let imported = roundtrip_spirv(
                &words,
                &options,
                target_env,
                &format!("roundtrip {version:?} {init_mode:?}"),
            );
            if init_mode == spv::ZeroInitializeWorkgroupMemoryMode::Native {
                assert!(
                    imported
                        .global_variables
                        .iter()
                        .filter(|(_, gv)| gv.space == naga::AddressSpace::WorkGroup)
                        .all(|(_, gv)| gv.init.is_none()),
                    "SPIR-V {version:?}: WorkGroup OpConstantNull must import as init: None"
                );
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn bounded_array_layout_conversions_scale_o1_in_code_size() {
    let mut spv10_word_counts = Vec::new();
    #[cfg(feature = "spv-in")]
    let mut spv14_expr_counts = Vec::new();

    for length in [16, 4096] {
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
        let bin_10 = rspirv::dr::load_words(&words_10).unwrap();
        assert_eq!(count_opcode(&bin_10, rspirv::spirv::Op::Phi), 0);
        assert_eq!(count_opcode(&bin_10, rspirv::spirv::Op::ULessThan), 2);
        assert_eq!(count_opcode(&bin_10, rspirv::spirv::Op::ULessThanEqual), 0);
        spv10_word_counts.push(words_10.len());

        #[cfg(feature = "spv-in")]
        {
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
            let bin_14 = rspirv::dr::load_words(&words_14).unwrap();
            assert!(count_opcode(&bin_14, rspirv::spirv::Op::CopyLogical) >= 1);
            assert_eq!(count_opcode(&bin_14, rspirv::spirv::Op::FunctionCall), 0);
            let imported = roundtrip_spirv(
                &words_14,
                &options_14,
                "vulkan1.1spv1.4",
                &format!("roundtrip array length {length}"),
            );
            let all_fns: Vec<_> = imported
                .functions
                .iter()
                .map(|(_, f)| f)
                .chain(imported.entry_points.iter().map(|ep| &ep.function))
                .collect();
            let mut loop_bounds = Vec::new();
            for function in &all_fns {
                if let Some(first @ naga::Statement::Loop { .. }) = function.body.first() {
                    panic!("loop without preceding zero-init store: {first:?}");
                }
                for [prev, statement] in function.body.array_windows::<2>() {
                    let naga::Statement::Loop {
                        ref body,
                        ref continuing,
                        ..
                    } = *statement
                    else {
                        continue;
                    };
                    match *prev {
                        naga::Statement::Store { value, .. }
                            if let naga::Expression::Literal(naga::Literal::U32(0)) =
                                function.expressions[value] => {}
                        ref other => {
                            panic!("expected zero-init store before loop, got {other:?}");
                        }
                    }
                    assert!(
                        continuing.iter().any(|s| match *s {
                            naga::Statement::Store { value, .. }
                                if let naga::Expression::Binary {
                                    op: naga::BinaryOperator::Add,
                                    right,
                                    ..
                                } = function.expressions[value] =>
                            {
                                matches!(
                                    function.expressions[right],
                                    naga::Expression::Literal(naga::Literal::U32(1))
                                )
                            }
                            _ => false,
                        }),
                        "expected `idx + 1u` store in continuing block, got {continuing:?}",
                    );
                    for inner in body {
                        let naga::Statement::If {
                            condition,
                            ref accept,
                            ref reject,
                        } = *inner
                        else {
                            continue;
                        };
                        let [naga::Statement::Break] = **accept else {
                            continue;
                        };
                        assert!(reject.is_empty());
                        match function.expressions[condition] {
                            naga::Expression::Binary {
                                op: naga::BinaryOperator::GreaterEqual,
                                left,
                                right,
                            } => {
                                assert!(
                                    matches!(
                                        function.expressions[left],
                                        naga::Expression::Load { .. }
                                    ),
                                    "unexpected loop break lhs: {:?}",
                                    function.expressions[left],
                                );
                                match function.expressions[right] {
                                    naga::Expression::Literal(naga::Literal::U32(bound)) => {
                                        loop_bounds.push(bound);
                                    }
                                    ref other => panic!("unexpected loop bound: {other:?}"),
                                }
                            }
                            ref other => panic!("unexpected loop break condition: {other:?}"),
                        }
                    }
                }
            }
            assert_eq!(loop_bounds, [length as u32, length as u32]);
            let expr_count: usize = all_fns.iter().map(|f| f.expressions.len()).sum();
            spv14_expr_counts.push(expr_count);
        }
    }

    assert!(
        spv10_word_counts[1] < spv10_word_counts[0] * 3,
        "{spv10_word_counts:?}"
    );
    #[cfg(feature = "spv-in")]
    assert!(
        spv14_expr_counts[1] < spv14_expr_counts[0] * 3,
        "{spv14_expr_counts:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn aggregate_array_transfers_between_memory_spaces() {
    validate_layouts(
        r#"
        override N: u32 = 4u;
        alias Values = array<vec3<f32>, 4>;
        @group(0) @binding(0) var<storage, read> input: Values;
        @group(0) @binding(1) var<storage, read_write> output: Values;
        var<workgroup> scratch: Values;
        var<workgroup> override_scratch: array<u32, N>;
        var<private> cached: Values;
        fn identity(value: Values) -> Values { return value; }
        @compute @workgroup_size(1) fn main() {
            override_scratch[0] = 1u;
            var local = identity(input);
            scratch = local;
            cached = identity(scratch);
            local = cached;
            local[0].x += f32(override_scratch[0]);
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

#[test]
#[cfg_attr(miri, ignore)]
fn explicit_member_padding_and_atomic_workgroup_accesses() {
    validate_layouts(
        r#"
        struct Item {
            @align(32) first: vec3<f32>,
            @size(32) second: u32,
            values: array<vec3<f32>, 2>,
        }
        @group(0) @binding(0) var<storage, read_write> output: Item;
        @group(0) @binding(1) var<storage, read_write> buffer_counters: array<atomic<u32>, 2>;
        var<workgroup> scratch: Item;
        var<workgroup> counters: array<atomic<u32>, 2>;
        @compute @workgroup_size(1) fn main() {
            scratch.first = vec3(1.0, 2.0, 3.0);
            scratch.second = 4u;
            scratch.values[1] = vec3(5.0, 6.0, 7.0);
            atomicStore(&counters[1], 8u);
            scratch.second += atomicLoad(&counters[1]);
            atomicAdd(&buffer_counters[1], atomicLoad(&counters[1]));
            output = scratch;
        }
        "#,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn runtime_storage_array_layout_and_length_are_preserved() {
    validate_layouts(
        r#"
        struct Buffer {
            header: vec4<u32>,
            values: array<vec3<f32>>,
        }
        @group(0) @binding(0) var<storage, read> input: Buffer;
        @group(0) @binding(1) var<storage, read_write> output: Buffer;
        var<workgroup> scratch: array<vec3<f32>, 4>;
        @compute @workgroup_size(1) fn main(@builtin(workgroup_id) group: vec3<u32>) {
            let index = group.x % 4u;
            let length = arrayLength(&input.values);
            scratch[index] = input.values[index % max(length, 1u)];
            output.header = vec4(arrayLength(&output.values));
            output.values[index] = scratch[index];
        }
        "#,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn immediate_buffer_keeps_explicit_layout() {
    validate_layouts(
        r#"
        struct Item {
            @size(16) count: u32,
            vector: vec3<f32>,
            matrix: mat3x3<f32>,
        }
        var<immediate> input: Item;
        var<workgroup> scratch: Item;
        @group(0) @binding(0) var<storage, read_write> output: Item;
        @compute @workgroup_size(1) fn main() {
            scratch = input;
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
    const FIRST = Item(7u, array(vec3(1.0, 2.0, 3.0), vec3(4.0, 5.0, 6.0)), mat2x2(vec2(7.0, 8.0), vec2(9.0, 10.0)));
    const SECOND = Item(11u, array(vec3(21.0, 22.0, 23.0), vec3(24.0, 25.0, 26.0)), mat2x2(vec2(27.0, 28.0), vec2(29.0, 30.0)));
    const PAIR = array<Item, 2>(FIRST, SECOND);
    var<private> cached = FIRST;
    var<private> cached_pair = PAIR;
    var<workgroup> scratch: Item;
    var<workgroup> scratch_pair: array<Item, 2>;
    @group(0) @binding(0) var<storage, read_write> output: array<Item, 4>;
    @compute @workgroup_size(1) fn main() {
        var local = SECOND;
        var local_pair = array<Item, 2>(SECOND, FIRST);
        scratch = cached;
        scratch_pair = cached_pair;
        output[0] = scratch;
        output[1] = local;
        output[2] = scratch_pair[1];
        output[3] = local_pair[0];
    }
"#;

fn constant_leaves(module: &rspirv::dr::Module, id: u32) -> Vec<u32> {
    use rspirv::{dr::Operand, spirv::Op};
    let instruction = module
        .types_global_values
        .iter()
        .find(|instruction| instruction.result_id == Some(id))
        .unwrap();
    match instruction.class.opcode {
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
                Operand::LiteralBit32(value) => value,
                _ => panic!("unexpected literal {operand:?}"),
            })
            .collect(),
        Op::ConstantNull => Vec::new(),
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
    validate_layouts(INITIALIZERS);
    let mixed_null_src = r#"
        struct PlainInner { @size(32) a: u32, b: u32 }
        struct Outer { tag: u32, inner: PlainInner }
        const C_MIXED: Outer = Outer(9u, PlainInner());
        @group(0) @binding(0) var<storage, read_write> out_outer: Outer;
        @compute @workgroup_size(1) fn main() {
            var local_a: PlainInner;
            var local_b: PlainInner;
            var local_outer: Outer = C_MIXED;
            out_outer = Outer(local_outer.tag + local_a.a + local_b.b, local_outer.inner);
        }
    "#;
    validate_layouts(mixed_null_src);
    {
        let (m_mod, m_info) = parse_and_validate(mixed_null_src);
        let m_words = spv::write_vec(
            &m_mod,
            &m_info,
            &spv::Options {
                lang_version: (1, 5),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let m_bin = rspirv::dr::load_words(m_words).unwrap();
        let explicit = explicit_layout_types(&m_bin);
        let implicit_nulls = m_bin
            .types_global_values
            .iter()
            .filter(|i| {
                i.class.opcode == Op::ConstantNull
                    && i.result_type.is_some_and(|ty| !explicit.contains(&ty))
            })
            .count();
        assert_eq!(
            implicit_nulls, 1,
            "implicit PlainInner OpConstantNull must be deduplicated across local_a/local_b/C_MIXED"
        );
    }
    {
        // `process_overrides` leaves `bitcast<u32>(override)` (`Expression::Bitcast`)
        // unfolded inside `LocalVariable::init`; `spv-out` must return `Err(Error::Override)`
        // rather than indexing an uncached constant expression.
        let (ov_raw, ov_raw_info) = parse_and_validate(
            "override K: f32 = 1.0;
             struct S { @size(16) a: u32, b: u32 }
             @compute @workgroup_size(1) fn main() {
                 var s: S = S(bitcast<u32>(K), 2u);
                 _ = s.a + s.b;
             }",
        );
        let (ov_mod, ov_info) = naga::back::pipeline_constants::process_overrides(
            &ov_raw,
            &ov_raw_info,
            None,
            &Default::default(),
        )
        .unwrap();
        for (version, _) in TARGETS {
            let err = spv::write_vec(
                &ov_mod,
                &ov_info,
                &spv::Options {
                    lang_version: version,
                    ..Default::default()
                },
                None,
            );
            assert!(
                matches!(err, Err(spv::Error::Override)),
                "expected Err(spv::Error::Override) on {version:?}, got {err:?}"
            );
        }
    }

    let (module, info) = parse_and_validate(INITIALIZERS);
    let words = spv::write_vec(
        &module,
        &info,
        &spv::Options {
            lang_version: (1, 5),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let binary = rspirv::dr::load_words(words).unwrap();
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
    let mut first = vec![7];
    first.extend((1..=10).map(|value| (value as f32).to_bits()));
    let mut second = vec![11];
    second.extend((21..=30).map(|value| (value as f32).to_bits()));
    let mut first_then_second = first.clone();
    first_then_second.extend_from_slice(&second);
    let mut second_then_first = second.clone();
    second_then_first.extend_from_slice(&first);
    assert!(initializers.contains(&(StorageClass::Private, first)));
    assert!(initializers.contains(&(StorageClass::Private, first_then_second)));
    assert!(initializers.contains(&(StorageClass::Function, second)));
    assert!(initializers.contains(&(StorageClass::Function, second_then_first)));
}

#[test]
#[cfg_attr(miri, ignore)]
fn dynamic_by_value_array_spills_use_implicit_function_layout() {
    use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};

    validate_layouts(
        r#"
        alias Values = array<u32, 4>;
        @group(0) @binding(0) var<storage, read> input: Values;
        @group(0) @binding(1) var<storage, read_write> output: u32;
        fn values() -> Values { return input; }
        @compute @workgroup_size(1) fn main(@builtin(workgroup_id) group: vec3<u32>) {
            output = values()[group.x % 4u];
        }
        "#,
    );
    {
        let (ov_raw, ov_raw_info) = parse_and_validate(
            "enable wgpu_ray_tracing_pipeline;
             override N: u32 = 4u;
             var<ray_payload> rp: array<u32, N>;
             @group(0) @binding(0) var<storage, read_write> out: u32;
             fn pick(a: array<u32, N>, i: u32) -> u32 { return a[i]; }
             @ray_generation fn main(@builtin(ray_invocation_id) id: vec3<u32>) { out = pick(rp, id.x); }",
        );
        let (ov_mod, ov_info) = naga::back::pipeline_constants::process_overrides(
            &ov_raw,
            &ov_raw_info,
            None,
            &Default::default(),
        )
        .unwrap();
        for &(version, environment) in &TARGETS[2..] {
            let _ = write_and_validate(
                &ov_mod,
                &ov_info,
                &spv::Options {
                    lang_version: version,
                    ..Default::default()
                },
                None,
                environment,
                &format!("override-sized array value parameter spill {version:?}"),
            );
        }
    }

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
        for (version, environment) in TARGETS {
            let _ = write_and_validate(
                &spill_mod,
                &spill_info,
                &spv::Options {
                    lang_version: version,
                    zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                    bounds_check_policies: BoundsCheckPolicies {
                        index: policy,
                        buffer: policy,
                        binding_array: policy,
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

    for (version, environment, mode) in [
        (
            (1, 4),
            "vulkan1.2",
            spv::ZeroInitializeWorkgroupMemoryMode::None,
        ),
        (
            (1, 5),
            "vulkan1.2",
            spv::ZeroInitializeWorkgroupMemoryMode::None,
        ),
        (
            (1, 4),
            "vulkan1.3",
            spv::ZeroInitializeWorkgroupMemoryMode::Native,
        ),
        (
            (1, 5),
            "vulkan1.3",
            spv::ZeroInitializeWorkgroupMemoryMode::Native,
        ),
        (
            (1, 4),
            "vulkan1.2",
            spv::ZeroInitializeWorkgroupMemoryMode::Polyfill,
        ),
        (
            (1, 5),
            "vulkan1.2",
            spv::ZeroInitializeWorkgroupMemoryMode::Polyfill,
        ),
    ] {
        for pipeline in [None, Some(&ts_ep), Some(&ms_ep)] {
            use rspirv::dr::Operand;
            use rspirv::spirv::{Op, StorageClass};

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
                &format!("mesh + task_payload SPIR-V {version:?} {mode:?}, ep={pipeline:?}"),
            );
            let binary = rspirv::dr::load_words(words).unwrap();
            let explicit = explicit_layout_types(&binary);
            let pointees = pointer_pointee_map(&binary);
            let mut task_payload_vars = 0usize;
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
                        assert_eq!(
                            inst.operands.len(),
                            1,
                            "TaskPayloadWorkgroupEXT must never emit an initializer ({mode:?})"
                        );
                        assert!(
                            !type_transitively_has_explicit_layout(&binary, &explicit, pointee),
                            "TaskPayloadWorkgroupEXT variable references explicit-layout type %{pointee}"
                        );
                    }
                    StorageClass::Workgroup => {
                        assert!(
                            !type_transitively_has_explicit_layout(&binary, &explicit, pointee),
                            "Workgroup variable references explicit-layout type %{pointee}"
                        );
                    }
                    StorageClass::StorageBuffer => {
                        storage_vars += 1;
                        assert!(
                            explicit.contains(&pointee),
                            "StorageBuffer variable must preserve explicit layout on %{pointee}"
                        );
                    }
                    _ => {}
                }
            }
            assert_eq!(task_payload_vars, 1);
            assert_eq!(storage_vars, 1);
        }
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

    for (version, environment) in [((1, 4), "vulkan1.2"), ((1, 5), "vulkan1.2")] {
        let _ = write_and_validate(
            &module,
            &info,
            &spv::Options {
                lang_version: version,
                ..Default::default()
            },
            None,
            environment,
            &format!("ray_query SPIR-V {version:?}"),
        );
    }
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
            assert_eq!(count_opcode(&binary, forbidden), 0, "SPIR-V {version:?}");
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
            for (version, environment) in [
                ((1, 0), "vulkan1.0"),
                ((1, 3), "vulkan1.1"),
                ((1, 4), "vulkan1.1spv1.4"),
                ((1, 5), "vulkan1.2"),
            ] {
                let options = spv::Options {
                    lang_version: version,
                    zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                    bounds_check_policies: BoundsCheckPolicies {
                        index: policy,
                        buffer: policy,
                        binding_array: policy,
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
                #[cfg(feature = "spv-in")]
                if is_load && policy == BoundsCheckPolicy::ReadZeroSkipWrite && version >= (1, 4) {
                    let _ = roundtrip_spirv(
                        &words,
                        &options,
                        environment,
                        &format!("RZSW OOB load roundtrip {label} {version:?}"),
                    );
                }
                if policy == BoundsCheckPolicy::ReadZeroSkipWrite {
                    use rspirv::dr::Operand;
                    use rspirv::spirv::{Op, StorageClass};

                    let binary = rspirv::dr::load_words(words).unwrap();
                    let decorated_types = explicit_layout_types(&binary);
                    let composite_types: naga::FastHashSet<u32> = binary
                        .types_global_values
                        .iter()
                        .filter(|i| matches!(i.class.opcode, Op::TypeStruct | Op::TypeArray))
                        .filter_map(|i| i.result_id)
                        .collect();
                    let mut wg_vars = naga::FastHashSet::default();
                    for inst in &binary.types_global_values {
                        if is_load && inst.class.opcode == Op::ConstantNull {
                            let ty = inst.result_type.unwrap();
                            if composite_types.contains(&ty) {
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

                    let entry_id = match binary.entry_points[0].operands[1] {
                        Operand::IdRef(id) => id,
                        ref other => panic!("unexpected entry point operand: {other:?}"),
                    };
                    let func = binary
                        .functions
                        .iter()
                        .find(|f| f.def.as_ref().and_then(|d| d.result_id) == Some(entry_id))
                        .unwrap();
                    let entry_label = func.blocks[0].label.as_ref().unwrap().result_id.unwrap();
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
                    assert!(!in_bounds_labels.is_empty());
                    assert!(!in_bounds_labels.contains(&entry_label));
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
                                (
                                    Op::Variable,
                                    &[Operand::StorageClass(StorageClass::Function), ..],
                                ) => {
                                    assert_eq!(block_id, entry_label);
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
    for source in [
        r#"
        struct Item {
            @size(32) tag: u32,
            values: array<vec3<u32>, 2>,
        }
        @group(0) @binding(0) var<storage, read_write> out_buf: array<Item, 2>;
        var<workgroup> wg_src: array<Item, 2>;
        var<workgroup> wg_dst: array<Item, 2>;
        @compute @workgroup_size(1) fn main() {
            let shared_copy = wg_src;
            wg_dst = shared_copy;
            out_buf = shared_copy;
        }
        "#,
        r#"
        struct Item {
            @size(32) tag: u32,
            values: array<vec3<u32>, 2>,
        }
        struct Wrapper {
            item: Item,
            extra: u32,
        }
        @group(0) @binding(0) var<storage, read_write> out_item: Item;
        var<workgroup> wg_src: Item;
        var<workgroup> wg_dst: Item;
        @compute @workgroup_size(1) fn main() {
            wg_dst = Wrapper(wg_src, 1u).item;
            out_item = wg_dst;
        }
        "#,
    ] {
        validate_layouts(source);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn private_and_function_preserve_explicit_layout_until_spirv_1_5() {
    use rspirv::spirv::Op;

    for source in [
        r#"
        struct Item {
            @size(32) tag: u32,
            values: array<vec3<u32>, 2>,
        }
        @group(0) @binding(0) var<storage, read> input: array<Item, 2>;
        @group(0) @binding(1) var<storage, read_write> output: array<Item, 2>;
        var<private> priv_buf: array<Item, 2>;
        @compute @workgroup_size(1) fn main() {
            priv_buf = input;
            var local_buf = priv_buf;
            output = local_buf;
        }
        "#,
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
    ] {
        let (module, info) = parse_and_validate(source);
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

    for (version, environment) in TARGETS {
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

    let (wg_alias_mod, wg_alias_info) = parse_and_validate(
        r#"
        alias ArrA = array<u32, 4>;
        alias OuterA = array<array<u32, 2>, 2>;
        const C_ARR = array<u32, 4>(1u, 2u, 3u, 4u);
        const C_OUTER = OuterA(array<u32, 2>(), array<u32, 2>(5u, 6u));
        var<workgroup> wg_named: ArrA;
        var<workgroup> wg_anon: array<u32, 4>;
        var<workgroup> wgo_named: OuterA;
        var<workgroup> wgo_anon: array<array<u32, 2>, 2>;
        @group(0) @binding(0) var<storage, read_write> out_sum: u32;
        @compute @workgroup_size(1) fn main() {
            wg_named = C_ARR;
            wg_anon = C_ARR;
            wgo_named = C_OUTER;
            wgo_anon = C_OUTER;
            out_sum = wg_named[3] + wg_anon[0] + wgo_named[1][1] + wgo_anon[0][0];
        }
        "#,
    );
    for (version, environment) in TARGETS {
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
        r#"
        alias ArrA = array<u32, 4>;
        alias OuterA = array<array<u32, 2>, 2>;
        const C_ARR = array<u32, 4>(1u, 2u, 3u, 4u);
        const C_OUTER = OuterA(array<u32, 2>(), array<u32, 2>(5u, 6u));
        var<private> p_named: ArrA = C_ARR;
        var<private> p_anon: array<u32, 4> = C_ARR;
        var<private> po_named: OuterA = C_OUTER;
        var<private> po_anon: array<array<u32, 2>, 2> = C_OUTER;
        @group(0) @binding(0) var<storage, read_write> out_sum: u32;
        @compute @workgroup_size(1) fn main() {
            var f_named: ArrA = C_ARR;
            var f_anon: array<u32, 4> = C_ARR;
            var fo_named: OuterA = C_OUTER;
            var fo_anon: array<array<u32, 2>, 2> = C_OUTER;
            p_named = C_ARR;
            p_anon = C_ARR;
            po_named = C_OUTER;
            po_anon = C_OUTER;
            out_sum = p_named[0] + p_anon[1] + po_named[1][0] + po_anon[0][1]
                + f_named[2] + f_anon[3] + fo_named[1][1] + fo_anon[0][0];
        }
        "#,
    );
    for (version, environment) in [((1, 5), "vulkan1.2"), ((1, 6), "vulkan1.3")] {
        let words = write_and_validate(
            &pf_alias_mod,
            &pf_alias_info,
            &spv::Options {
                lang_version: version,
                ..Default::default()
            },
            None,
            environment,
            &format!("private/function alias constant folding {version:?}"),
        );
        let binary = rspirv::dr::load_words(words).unwrap();
        assert_eq!(count_opcode(&binary, Op::CopyLogical), 0);
        assert_eq!(count_opcode(&binary, Op::FunctionCall), 0);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pre_1_4_layout_helpers_pass_pointers_and_delegate_large_struct_elements() {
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
    assert!(binary.functions.len() >= 5);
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
        let entry_id = match binary.entry_points[0].operands[1] {
            Operand::IdRef(id) => id,
            ref other => panic!("unexpected entry point operand: {other:?}"),
        };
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
                    "expected 4 reused layout_temporaries in main"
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
    let nested_bin = rspirv::dr::load_words(&nested_words).unwrap();
    assert_eq!(nested_bin.functions.len(), 7);
    assert_eq!(count_opcode(&nested_bin, Op::Phi), 0);
    assert_eq!(count_opcode(&nested_bin, Op::LoopMerge), 8);
    assert_eq!(count_opcode(&nested_bin, Op::FunctionCall), 8);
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
        let entry_id = match nested_bin.entry_points[0].operands[1] {
            Operand::IdRef(id) => id,
            ref other => panic!("unexpected entry point operand: {other:?}"),
        };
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
            }
        }
    }
    #[cfg(feature = "spv-in")]
    let _ = roundtrip_spirv(
        &nested_words,
        &options_10,
        "vulkan1.0",
        "roundtrip pre-1.4 nested array peeling",
    );

    // 3. Wide struct fanout (`16 x Mid60` where `initial_struct_budget(16) == 48 < 60`)
    //    delegates all 16 fields to a cached sub-helper (`2` outer + `2 * 16` inner = `34` calls).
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
    assert_eq!(count_opcode(&fan_bin, Op::FunctionCall), 34);
}

#[test]
#[cfg_attr(miri, ignore)]
fn array_free_struct_transfers_inline_without_copy_logical_or_helpers() {
    use rspirv::spirv::Op;

    let (module, info) = parse_and_validate(
        r#"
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
        "#,
    );

    for (version, environment) in TARGETS {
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

    const DIAMOND_TARGETS: [((u8, u8), &str); 3] = [
        ((1, 3), "vulkan1.1"),
        ((1, 4), "vulkan1.1spv1.4"),
        ((1, 5), "vulkan1.2"),
    ];
    let (module_11, info_11) = parse_and_validate(&build_diamond(11));
    let (module_12, info_12) = parse_and_validate(&build_diamond(12));
    for (version, environment) in DIAMOND_TARGETS {
        let options = spv::Options {
            lang_version: version,
            zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
            ..Default::default()
        };
        let words_11 = write_and_validate(
            &module_11,
            &info_11,
            &options,
            None,
            environment,
            &format!("diamond struct depth 11, SPIR-V {version:?}"),
        );
        let words_12 = write_and_validate(
            &module_12,
            &info_12,
            &options,
            None,
            environment,
            &format!("diamond struct depth 12, SPIR-V {version:?}"),
        );
        let word_limit = if version >= (1, 5) { 1000 } else { 6000 };
        assert!(words_11.len() < word_limit);
        assert!(words_12.len().saturating_sub(words_11.len()) < 500);
        let binary_11 = rspirv::dr::load_words(words_11).unwrap();
        let expected_copy_logical = if version < (1, 5) { 0 } else { 2 };
        assert_eq!(
            count_opcode(&binary_11, rspirv::spirv::Op::CopyLogical),
            expected_copy_logical
        );
    }

    #[cfg(feature = "spv-in")]
    {
        let (module_8, info_8) = parse_and_validate(&build_diamond(8));
        for (version, environment) in DIAMOND_TARGETS {
            let options = spv::Options {
                lang_version: version,
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                ..Default::default()
            };
            let words = spv::write_vec(&module_8, &info_8, &options, None).unwrap();
            let _ = roundtrip_spirv(
                &words,
                &options,
                environment,
                &format!("diamond roundtrip {version:?}"),
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn vertex_force_point_size_with_local_output_struct_uses_implicit_layout() {
    let (module, info) = parse_and_validate(
        r#"
        struct VsOut {
            @builtin(position) pos: vec4<f32>,
            @location(0) uv: vec2<f32>,
        }
        @group(0) @binding(0) var<uniform> scale: vec4<f32>;

        @vertex fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
            var local_out: VsOut;
            local_out.pos = vec4<f32>(f32(vi), 0.0, 0.0, 1.0) * scale;
            local_out.uv = vec2<f32>(0.5, 0.25);
            return local_out;
        }
        "#,
    );

    let vs_ep = spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Vertex,
        entry_point: "vs_main".into(),
    };
    for (version, environment) in [((1, 4), "vulkan1.1spv1.4"), ((1, 5), "vulkan1.2")] {
        let _ = write_and_validate(
            &module,
            &info,
            &spv::Options {
                lang_version: version,
                flags: spv::WriterFlags::FORCE_POINT_SIZE | spv::WriterFlags::DEBUG,
                ..Default::default()
            },
            Some(&vs_ep),
            environment,
            &format!("vertex FORCE_POINT_SIZE + local VsOut {version:?}"),
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn extended_scalars_multi_ep_and_coop_matrix_layout_conversions() {
    let (ext_mod, ext_info) = parse_and_validate(
        r#"
        enable f16;
        enable wgpu_f64;
        struct WideRecord {
            @size(16) half_pair: vec2<f16>,
            half_mat: mat2x2<f16>,
            @align(16) signed64: i64,
            unsigned64: u64,
            float64: f64,
            tail: array<vec3<f16>, 2>,
        }
        @group(0) @binding(0) var<storage, read> src_rec: WideRecord;
        @group(0) @binding(1) var<storage, read_write> dst_rec: WideRecord;
        var<workgroup> wg_rec: WideRecord;
        var<private> priv_rec: WideRecord;

        @compute @workgroup_size(1)
        fn main() {
            wg_rec = src_rec;
            priv_rec = wg_rec;
            var fn_rec: WideRecord = priv_rec;
            dst_rec = fn_rec;
        }
        "#,
    );
    for (version, environment) in TARGETS {
        let options = spv::Options {
            lang_version: version,
            zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
            use_storage_input_output_16: false,
            ..Default::default()
        };
        let words = write_and_validate(
            &ext_mod,
            &ext_info,
            &options,
            None,
            environment,
            &format!("WideRecord {version:?}"),
        );
        #[cfg(feature = "spv-in")]
        if version >= (1, 4) {
            let _ = roundtrip_spirv(
                &words,
                &spv::Options {
                    lang_version: version,
                    ..Default::default()
                },
                environment,
                &format!("re-exported WideRecord {version:?}"),
            );
        }
        #[cfg(not(feature = "spv-in"))]
        let _ = words;
    }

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
    let check_implicit_pointers = |words: &[u32], version: (u8, u8), ctx: &str| {
        let binary = rspirv::dr::load_words(words).unwrap();
        let explicit = explicit_layout_types(&binary);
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
                }
            }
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
            check_implicit_pointers(&words, version, &ctx);
        }
    }
    #[cfg(feature = "spv-in")]
    {
        let all_ep_words = write_and_validate(
            &multi_mod,
            &multi_info,
            &spv::Options {
                lang_version: (1, 4),
                ..Default::default()
            },
            None,
            "vulkan1.1spv1.4",
            "multi-EP all 1.4",
        );
        let bytes: Vec<u8> = all_ep_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let imported =
            naga::front::spv::parse_u8_slice(&bytes, &naga::front::spv::Options::default())
                .unwrap();
        let imported_info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&imported)
            .unwrap();
        for (version, environment) in [((1, 0), "vulkan1.0"), ((1, 5), "vulkan1.2")] {
            let ctx = format!("imported multi-EP ep_vs {version:?}");
            let words = write_and_validate(
                &imported,
                &imported_info,
                &spv::Options {
                    lang_version: version,
                    ..Default::default()
                },
                Some(&spv::PipelineOptions {
                    shader_stage: naga::ShaderStage::Vertex,
                    entry_point: "ep_vs".into(),
                }),
                environment,
                &ctx,
            );
            check_implicit_pointers(&words, version, &ctx);
        }
    }

    let (coop_mod, coop_info) = parse_and_validate(
        r#"
        enable wgpu_cooperative_matrix;
        struct CoopEnv {
            first: coop_mat8x8<f32, A>,
            tiles: array<coop_mat8x8<f32, C>, 2>,
        }
        var<private> priv_coop: CoopEnv;
        @group(0) @binding(0) var<storage, read_write> ext: array<f32>;

        @compute @workgroup_size(8, 8, 1)
        fn main() {
            var local_coop: CoopEnv = priv_coop;
            local_coop.tiles[0] = coopLoad<coop_mat8x8<f32, C>>(&ext[0]);
            priv_coop = local_coop;
            coopStore(priv_coop.tiles[0], &ext[0]);
        }
        "#,
    );
    let _ = write_and_validate(
        &coop_mod,
        &coop_info,
        &spv::Options {
            lang_version: (1, 5),
            ..Default::default()
        },
        None,
        "vulkan1.2",
        "CoopEnv Private/Function (1, 5)",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn writer_reuse_resets_layout_caches() {
    let first_init = parse_and_validate(INITIALIZERS);
    let nested_const = parse_and_validate(
        r#"
        struct PlainInner { v: vec4<u32>, k: u32 }
        struct Outer { @size(32) pad: u32, inner: PlainInner }
        const C_OUTER: Outer = Outer(9u, PlainInner(vec4<u32>(1u, 2u, 3u, 4u), 5u));
        var<private> priv_outer: Outer = C_OUTER;
        var<workgroup> wg_outer: Outer;
        @group(0) @binding(0) var<storage, read_write> out_outer: Outer;
        @compute @workgroup_size(1) fn main() {
            var fn_outer: Outer = C_OUTER;
            wg_outer = priv_outer;
            out_outer = wg_outer;
            out_outer.pad += fn_outer.inner.k;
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
    for (version, environment) in [((1, 3), "vulkan1.1"), ((1, 5), "vulkan1.2")] {
        writer
            .set_options(&spv::Options {
                lang_version: version,
                flags: spv::WriterFlags::DEBUG,
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                ..Default::default()
            })
            .unwrap();
        for (idx, pair) in [&first_init, &nested_const, &scalar_only, &nested_const]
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
                for id in implicit_structs {
                    match names.get(&id).copied() {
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
                }
            }
        }
    }
}
