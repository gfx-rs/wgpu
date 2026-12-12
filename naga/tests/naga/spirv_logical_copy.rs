#![cfg(feature = "spv-in")]

use naga::valid::{Capabilities, ValidationError, ValidationFlags, Validator};
use rspirv::binary::Assemble as _;
use rspirv::dr::{Builder, InsertPoint, Instruction, Operand};
use rspirv::spirv::{
    AddressingModel, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl,
    LoopControl, MemoryModel, Op, StorageClass,
};

use crate::validate_spirv_words as validate_words;

fn new_compute_builder(version: (u8, u8)) -> (Builder, u32, u32) {
    let mut b = Builder::new();
    b.set_version(version.0, version.1);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, vec![]);
    (b, void_ty, fn_ty)
}

fn finish_compute_entry(mut b: Builder, main_fn: u32, iface: impl AsRef<[u32]>) -> Vec<u32> {
    b.entry_point(ExecutionModel::GLCompute, main_fn, "main", iface);
    b.execution_mode(main_fn, ExecutionMode::LocalSize, [1, 1, 1]);
    b.module().assemble()
}

fn build_single_block_compute(
    version: (u8, u8),
    build: impl FnOnce(&mut Builder, &mut Vec<u32>),
) -> Vec<u32> {
    let (mut b, void_ty, fn_ty) = new_compute_builder(version);
    let main_fn = b
        .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let mut iface = Vec::new();
    build(&mut b, &mut iface);
    b.ret().unwrap();
    b.end_function().unwrap();
    let module = b.module_mut();
    let globals = &mut module.types_global_values;
    globals.extend(
        module.functions[0].blocks[0]
            .instructions
            .extract_if(.., |inst| {
                inst.class.opcode == Op::Variable
                    && inst.operands.first() != Some(&Operand::StorageClass(StorageClass::Function))
            }),
    );
    finish_compute_entry(b, main_fn, iface)
}

fn raw_type_struct(b: &mut Builder, members: impl IntoIterator<Item = u32>) -> u32 {
    let id = b.id();
    let ops = members.into_iter().map(Operand::IdRef).collect();
    b.module_mut()
        .types_global_values
        .push(Instruction::new(Op::TypeStruct, None, Some(id), ops));
    id
}

fn raw_type_array(b: &mut Builder, elem: u32, len: u32) -> u32 {
    let id = b.id();
    b.module_mut().types_global_values.push(Instruction::new(
        Op::TypeArray,
        None,
        Some(id),
        vec![Operand::IdRef(elem), Operand::IdRef(len)],
    ));
    id
}

fn decorate_offsets(b: &mut Builder, struct_id: u32, offsets: &[(u32, u32)]) {
    for &(member, offset) in offsets {
        b.member_decorate(
            struct_id,
            member,
            Decoration::Offset,
            [Operand::LiteralBit32(offset)],
        );
    }
}

fn decorate_binding(b: &mut Builder, var_id: u32, set: u32, binding: u32) {
    b.decorate(
        var_id,
        Decoration::DescriptorSet,
        [Operand::LiteralBit32(set)],
    );
    b.decorate(
        var_id,
        Decoration::Binding,
        [Operand::LiteralBit32(binding)],
    );
}

fn emit_copy_logical(b: &mut Builder, result_ty: u32, operand: u32) -> u32 {
    let id = b.id();
    b.insert_into_block(
        InsertPoint::End,
        Instruction::new(
            Op::CopyLogical,
            Some(result_ty),
            Some(id),
            vec![Operand::IdRef(operand)],
        ),
    )
    .unwrap();
    id
}

fn parse_spv(words: &[u32]) -> Result<naga::Module, naga::front::spv::Error> {
    naga::front::spv::Frontend::new(words.iter().copied(), &naga::front::spv::Options::default())
        .parse()
}

fn validate_module(
    module: &naga::Module,
) -> Result<naga::valid::ModuleInfo, Box<naga::WithSpan<ValidationError>>> {
    Validator::new(ValidationFlags::all(), Capabilities::all()).validate(module)
}

#[test]
#[cfg_attr(miri, ignore)]
fn copy_logical_roundtrips_open_emitter_and_loop_spill() {
    // 1. Cross-block dominance spill (`BodyFragment::Loop` -> merge block) alongside an active emitter.
    {
        let (mut b, void_ty, fn_ty) = new_compute_builder((1, 4));
        let u32_ty = b.type_int(32, 0);
        let c1 = b.constant_bit32(u32_ty, 1);
        let c2 = b.constant_bit32(u32_ty, 2);
        // Longer than `MAX_UNROLLED_ARRAY_LEN`, so the copy lowers to a loop.
        let c9 = b.constant_bit32(u32_ty, 9);

        let arr_src = b.type_array(u32_ty, c9);
        b.decorate(
            arr_src,
            Decoration::ArrayStride,
            [Operand::LiteralBit32(16)],
        );
        let arr_dst = raw_type_array(&mut b, u32_ty, c9);
        let s_src = b.type_struct([arr_src, u32_ty]);
        b.decorate(s_src, Decoration::Block, []);
        decorate_offsets(&mut b, s_src, &[(0, 0), (1, 144)]);
        let s_dst = b.type_struct([arr_dst, u32_ty]);

        let ptr_sb = b.type_pointer(None, StorageClass::StorageBuffer, s_src);
        let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, s_dst);
        let ptr_wg_u32 = b.type_pointer(None, StorageClass::Workgroup, u32_ty);
        let sb_in = b.variable(ptr_sb, None, StorageClass::StorageBuffer, None);
        decorate_binding(&mut b, sb_in, 0, 0);
        b.decorate(sb_in, Decoration::NonWritable, []);
        let wg_a = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
        let wg_b = b.variable(ptr_wg, None, StorageClass::Workgroup, None);

        let main_fn = b
            .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
            .unwrap();
        b.begin_block(None).unwrap();
        let (hdr, body, cont, merge) = (b.id(), b.id(), b.id(), b.id());
        b.branch(hdr).unwrap();

        b.begin_block(Some(hdr)).unwrap();
        b.loop_merge(merge, cont, LoopControl::NONE, []).unwrap();
        b.branch(body).unwrap();

        b.begin_block(Some(body)).unwrap();
        let loaded = b.load(s_src, None, sb_in, None, []).unwrap();
        let copied_in_loop = emit_copy_logical(&mut b, s_dst, loaded);
        b.branch(merge).unwrap();

        b.begin_block(Some(cont)).unwrap();
        b.branch(hdr).unwrap();

        b.begin_block(Some(merge)).unwrap();
        let open_emit_val = b.i_add(u32_ty, None, c1, c2).unwrap();
        let copied_in_merge = emit_copy_logical(&mut b, s_dst, loaded);
        b.store(wg_a, copied_in_loop, None, []).unwrap();
        b.store(wg_b, copied_in_merge, None, []).unwrap();
        let tail_ptr = b.access_chain(ptr_wg_u32, None, wg_b, [c1]).unwrap();
        b.store(tail_ptr, open_emit_val, None, []).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();

        let words = finish_compute_entry(b, main_fn, [sb_in, wg_a, wg_b]);
        validate_words(&words, "vulkan1.2", "cross-block OpCopyLogical spill");
        let imported = parse_spv(&words).unwrap();
        validate_module(&imported).unwrap();
    }

    // 2. Array of mixed structs (`[inner_arr, flat_struct]`) descends by pointer:
    //    `flat_struct` composes by value (1 whole-struct `Store`) while `DstMixed` avoids whole-struct `Compose`.
    {
        let words = build_single_block_compute((1, 4), |b, iface| {
            let u32_ty = b.type_int(32, 0);
            let c2 = b.constant_bit32(u32_ty, 2);
            let c3 = b.constant_bit32(u32_ty, 3);
            let flat_src = b.type_struct([u32_ty, u32_ty]);
            b.name(flat_src, "SrcFlat");
            decorate_offsets(b, flat_src, &[(0, 0), (1, 16)]);
            let flat_dst = raw_type_struct(b, [u32_ty, u32_ty]);
            b.name(flat_dst, "DstFlat");
            let inner_arr_src = b.type_array(u32_ty, c2);
            b.decorate(
                inner_arr_src,
                Decoration::ArrayStride,
                [Operand::LiteralBit32(16)],
            );
            let inner_arr_dst = raw_type_array(b, u32_ty, c2);
            let elem_src = b.type_struct([inner_arr_src, flat_src]);
            b.name(elem_src, "SrcMixed");
            decorate_offsets(b, elem_src, &[(0, 0), (1, 32)]);
            let elem_dst = raw_type_struct(b, [inner_arr_dst, flat_dst]);
            b.name(elem_dst, "DstMixed");
            let arr_src = b.type_array(elem_src, c3);
            b.decorate(
                arr_src,
                Decoration::ArrayStride,
                [Operand::LiteralBit32(64)],
            );
            let arr_dst = raw_type_array(b, elem_dst, c3);
            let block_src = b.type_struct([arr_src]);
            b.decorate(block_src, Decoration::Block, []);
            decorate_offsets(b, block_src, &[(0, 0)]);
            let ptr_sb = b.type_pointer(None, StorageClass::StorageBuffer, block_src);
            let ptr_sb_arr = b.type_pointer(None, StorageClass::StorageBuffer, arr_src);
            let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, arr_dst);
            let sb_in = b.variable(ptr_sb, None, StorageClass::StorageBuffer, None);
            decorate_binding(b, sb_in, 0, 0);
            b.decorate(sb_in, Decoration::NonWritable, []);
            let wg_out = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
            iface.extend([sb_in, wg_out]);
            let c0 = b.constant_bit32(u32_ty, 0);
            let in_ptr = b.access_chain(ptr_sb_arr, None, sb_in, [c0]).unwrap();
            let loaded = b.load(arr_src, None, in_ptr, None, []).unwrap();
            let copied = emit_copy_logical(b, arr_dst, loaded);
            b.store(wg_out, copied, None, []).unwrap();
        });
        validate_words(&words, "vulkan1.2", "array of structs with inner array");
        let imported = parse_spv(&words).unwrap();
        validate_module(&imported).unwrap();
        let dst_flat_ty = imported
            .types
            .iter()
            .find_map(|(h, ty)| (ty.name.as_deref() == Some("DstFlat")).then_some(h))
            .unwrap();
        let dst_mixed_ty = imported
            .types
            .iter()
            .find_map(|(h, ty)| (ty.name.as_deref() == Some("DstMixed")).then_some(h))
            .unwrap();
        let (_, main_fn) = imported.functions.iter().next().unwrap();
        assert!(main_fn.expressions.iter().any(
            |(_, expr)| matches!(*expr, naga::Expression::Compose { ty, .. } if ty == dst_flat_ty)
        ));
        assert!(!main_fn.expressions.iter().any(
            |(_, expr)| matches!(*expr, naga::Expression::Compose { ty, .. } if ty == dst_mixed_ty)
        ));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn copy_logical_scales_o1_in_array_length() {
    let build_for_len = |len: u32| {
        let words = build_single_block_compute((1, 4), |b, iface| {
            let f32_ty = b.type_float(32, None);
            let vec2_ty = b.type_vector(f32_ty, 2);
            let u32_ty = b.type_int(32, 0);
            let c0 = b.constant_bit32(u32_ty, 0);
            let c_len = b.constant_bit32(u32_ty, len);

            let item_src = raw_type_struct(b, [vec2_ty, f32_ty]);
            decorate_offsets(b, item_src, &[(0, 0), (1, 16)]);
            let item_dst = raw_type_struct(b, [vec2_ty, f32_ty]);

            let arr_src = raw_type_array(b, item_src, c_len);
            b.decorate(
                arr_src,
                Decoration::ArrayStride,
                [Operand::LiteralBit32(32)],
            );
            let arr_dst = raw_type_array(b, item_dst, c_len);

            let sb_block = raw_type_struct(b, [arr_src]);
            b.decorate(sb_block, Decoration::Block, []);
            decorate_offsets(b, sb_block, &[(0, 0)]);

            let ptr_sb_block = b.type_pointer(None, StorageClass::StorageBuffer, sb_block);
            let ptr_sb_arr = b.type_pointer(None, StorageClass::StorageBuffer, arr_src);
            let ptr_wg_arr = b.type_pointer(None, StorageClass::Workgroup, arr_dst);

            let sb_in = b.variable(ptr_sb_block, None, StorageClass::StorageBuffer, None);
            decorate_binding(b, sb_in, 0, 0);
            b.decorate(sb_in, Decoration::NonWritable, []);
            let wg_out = b.variable(ptr_wg_arr, None, StorageClass::Workgroup, None);
            iface.extend([sb_in, wg_out]);

            let src_ptr = b.access_chain(ptr_sb_arr, None, sb_in, [c0]).unwrap();
            let loaded = b.load(arr_src, None, src_ptr, None, []).unwrap();
            let copied = emit_copy_logical(b, arr_dst, loaded);
            b.store(wg_out, copied, None, []).unwrap();
        });
        validate_words(
            &words,
            "vulkan1.2",
            &format!("array OpCopyLogical len={len}"),
        );
        let imported = parse_spv(&words).unwrap();
        validate_module(&imported).unwrap();
        imported
    };

    let small = build_for_len(16);
    let large = build_for_len(4096);
    let (_, small_fn) = small.functions.iter().next().unwrap();
    let (_, large_fn) = large.functions.iter().next().unwrap();

    assert!(small_fn
        .body
        .iter()
        .any(|stmt| matches!(*stmt, naga::Statement::Loop { .. })));
    assert!(small_fn.expressions.iter().any(|(_, expr)| matches!(
        *expr,
        naga::Expression::Binary {
            op: naga::BinaryOperator::GreaterEqual,
            ..
        }
    )));
    assert_eq!(small_fn.expressions.len(), large_fn.expressions.len());
    assert_eq!(
        small_fn.local_variables.len(),
        large_fn.local_variables.len()
    );
    assert_eq!(small_fn.body.len(), large_fn.body.len());

    // Arrays of at most `MAX_UNROLLED_ARRAY_LEN` array-free elements unroll into
    // `AccessIndex` + `Compose` without local variables or loops.
    for len in [4, 8] {
        let tiny = build_for_len(len);
        let (_, tiny_fn) = tiny.functions.iter().next().unwrap();
        assert!(!tiny_fn
            .body
            .iter()
            .any(|stmt| matches!(*stmt, naga::Statement::Loop { .. })));
        assert!(tiny_fn.local_variables.is_empty());
        assert!(tiny_fn.expressions.iter().any(|(_, expr)| matches!(
            *expr,
            naga::Expression::Compose { ref components, .. } if components.len() == len as usize
        )));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn copy_logical_enforces_depth_and_node_budgets() {
    // `libtest` spawns test threads with a 2 MiB stack by default (and CI may set a larger
    // `RUST_MIN_STACK`), so run all depth and budget checks on an explicit 1 MiB stack.
    std::thread::Builder::new()
        .stack_size(1024 * 1024)
        .spawn(copy_logical_enforces_depth_and_node_budgets_inner)
        .unwrap()
        .join()
        .unwrap();
}

fn copy_logical_enforces_depth_and_node_budgets_inner() {
    // 1. `source != target` unrolling enforces `MAX_LOGICAL_COPY_DEPTH = 64`, whereas
    //    deduplicated `source == target` composites lower in `O(1)` without `Compose` or depth rejection.
    for (differing, depth, should_succeed) in
        [(true, 64usize, true), (true, 65, false), (false, 65, true)]
    {
        let words = build_single_block_compute((1, 4), |b, iface| {
            let u32_ty = b.type_int(32, 0);
            let c0 = b.constant_bit32(u32_ty, 0);
            let mut src_ty = raw_type_struct(b, [u32_ty, u32_ty]);
            decorate_offsets(b, src_ty, &[(0, 0), (1, if differing { 16 } else { 4 })]);
            let mut dst_ty = raw_type_struct(b, [u32_ty, u32_ty]);
            for _ in 1..depth {
                src_ty = raw_type_struct(b, [src_ty]);
                decorate_offsets(b, src_ty, &[(0, 0)]);
                dst_ty = raw_type_struct(b, [dst_ty]);
            }
            let sb_block = raw_type_struct(b, [src_ty]);
            b.decorate(sb_block, Decoration::Block, []);
            decorate_offsets(b, sb_block, &[(0, 0)]);
            let ptr_sb_block = b.type_pointer(None, StorageClass::StorageBuffer, sb_block);
            let ptr_sb_src = b.type_pointer(None, StorageClass::StorageBuffer, src_ty);
            let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, dst_ty);
            let sb_in = b.variable(ptr_sb_block, None, StorageClass::StorageBuffer, None);
            decorate_binding(b, sb_in, 0, 0);
            b.decorate(sb_in, Decoration::NonWritable, []);
            let wg_var = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
            iface.extend([sb_in, wg_var]);
            let src_ptr = b.access_chain(ptr_sb_src, None, sb_in, [c0]).unwrap();
            let src_val = b.load(src_ty, None, src_ptr, None, []).unwrap();
            let copied = emit_copy_logical(b, dst_ty, src_val);
            b.store(wg_var, copied, None, []).unwrap();
        });
        validate_words(
            &words,
            "vulkan1.2",
            &format!("differing={differing} depth={depth}"),
        );
        let parsed = parse_spv(&words);
        if should_succeed {
            let imported = parsed.unwrap();
            if !differing {
                assert!(!imported
                    .functions
                    .iter()
                    .next()
                    .unwrap()
                    .1
                    .expressions
                    .iter()
                    .any(|(_, e)| matches!(*e, naga::Expression::Compose { .. })));
            }
            validate_module(&imported).unwrap();
        } else {
            assert!(
                matches!(parsed, Err(naga::front::spv::Error::UnsupportedType(_))),
                "differing={differing} depth={depth}: expected UnsupportedType, got {parsed:?}",
            );
        }
    }

    // 2. Nested `source != target` arrays enforce `MAX_LOGICAL_COPY_ARRAY_DEPTH = 16` so
    //    recursive `Validator::validate_block_impl` frames fit within a 1 MiB thread stack.
    for (array_depth, should_succeed) in [(16usize, true), (17, false)] {
        let words = build_single_block_compute((1, 4), |b, iface| {
            let u32_ty = b.type_int(32, 0);
            let c0 = b.constant_bit32(u32_ty, 0);
            let c1 = b.constant_bit32(u32_ty, 1);
            let mut src_ty = u32_ty;
            let mut dst_ty = u32_ty;
            for _ in 0..array_depth {
                src_ty = raw_type_array(b, src_ty, c1);
                b.decorate(src_ty, Decoration::ArrayStride, [Operand::LiteralBit32(16)]);
                dst_ty = raw_type_array(b, dst_ty, c1);
            }
            let sb_block = raw_type_struct(b, [src_ty]);
            b.decorate(sb_block, Decoration::Block, []);
            decorate_offsets(b, sb_block, &[(0, 0)]);
            let ptr_sb_block = b.type_pointer(None, StorageClass::StorageBuffer, sb_block);
            let ptr_sb_src = b.type_pointer(None, StorageClass::StorageBuffer, src_ty);
            let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, dst_ty);
            let sb_in = b.variable(ptr_sb_block, None, StorageClass::StorageBuffer, None);
            decorate_binding(b, sb_in, 0, 0);
            b.decorate(sb_in, Decoration::NonWritable, []);
            let wg_var = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
            iface.extend([sb_in, wg_var]);
            let src_ptr = b.access_chain(ptr_sb_src, None, sb_in, [c0]).unwrap();
            let src_val = b.load(src_ty, None, src_ptr, None, []).unwrap();
            let copied = emit_copy_logical(b, dst_ty, src_val);
            b.store(wg_var, copied, None, []).unwrap();
        });
        validate_words(
            &words,
            "vulkan1.2",
            &format!("nested array CopyLogical depth={array_depth}"),
        );
        let parsed = parse_spv(&words);
        if should_succeed {
            validate_module(&parsed.unwrap()).unwrap();
        } else {
            assert!(
                matches!(parsed, Err(naga::front::spv::Error::UnsupportedType(_))),
                "array_depth={array_depth}: expected UnsupportedType, got {parsed:?}",
            );
        }
    }

    // 3. Diamond struct graphs exceeding `MAX_LOGICAL_COPY_NODES = 65_536` (`2^17 - 2`
    //    expanded pairs across 15 `StorageBuffer -> Workgroup` diamond levels) are rejected.
    let diamond_words = build_single_block_compute((1, 4), |b, iface| {
        let u32_ty = b.type_int(32, 0);
        let c0 = b.constant_bit32(u32_ty, 0);
        let mut src_ty = raw_type_struct(b, [u32_ty, u32_ty]);
        decorate_offsets(b, src_ty, &[(0, 0), (1, 12)]);
        let mut elem_size = 16u32;
        let mut dst_ty = raw_type_struct(b, [u32_ty, u32_ty]);
        for _ in 0..15 {
            src_ty = raw_type_struct(b, [src_ty, src_ty]);
            decorate_offsets(b, src_ty, &[(0, 0), (1, elem_size)]);
            elem_size *= 2;
            dst_ty = raw_type_struct(b, [dst_ty, dst_ty]);
        }
        let sb_block = raw_type_struct(b, [src_ty]);
        b.decorate(sb_block, Decoration::Block, []);
        decorate_offsets(b, sb_block, &[(0, 0)]);
        let ptr_sb_block = b.type_pointer(None, StorageClass::StorageBuffer, sb_block);
        let ptr_sb_src = b.type_pointer(None, StorageClass::StorageBuffer, src_ty);
        let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, dst_ty);
        let sb_in = b.variable(ptr_sb_block, None, StorageClass::StorageBuffer, None);
        decorate_binding(b, sb_in, 0, 0);
        b.decorate(sb_in, Decoration::NonWritable, []);
        let wg_var = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
        iface.extend([sb_in, wg_var]);
        let src_ptr = b.access_chain(ptr_sb_src, None, sb_in, [c0]).unwrap();
        let src_val = b.load(src_ty, None, src_ptr, None, []).unwrap();
        let copied = emit_copy_logical(b, dst_ty, src_val);
        b.store(wg_var, copied, None, []).unwrap();
    });
    validate_words(&diamond_words, "vulkan1.2", "diamond CopyLogical budget");
    let parsed_diamond = parse_spv(&diamond_words);
    assert!(
        matches!(
            parsed_diamond,
            Err(naga::front::spv::Error::UnsupportedType(_))
        ),
        "expected UnsupportedType on 15-level diamond, got {parsed_diamond:?}",
    );
}

#[test]
fn copy_logical_rejects_invalid_operands() {
    for bad_case in [
        "same_type_id",
        "scalar",
        "deduplicated_pointer",
        "array_length_mismatch",
        "struct_arity_mismatch",
        "nested_element_mismatch",
    ] {
        let bad_words = build_single_block_compute((1, 4), |b, iface| {
            let u32_ty = b.type_int(32, 0);
            match bad_case {
                "same_type_id" => {
                    let s_wg = raw_type_struct(b, [u32_ty]);
                    let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, s_wg);
                    let wg_var = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
                    iface.push(wg_var);
                    let wg_val = b.load(s_wg, None, wg_var, None, []).unwrap();
                    let _ = emit_copy_logical(b, s_wg, wg_val);
                }
                "scalar" => {
                    let c0 = b.constant_bit32(u32_ty, 0);
                    let u32_alias = b.id();
                    b.module_mut().types_global_values.push(Instruction::new(
                        Op::TypeInt,
                        None,
                        Some(u32_alias),
                        vec![Operand::LiteralBit32(32), Operand::LiteralBit32(0)],
                    ));
                    let _ = emit_copy_logical(b, u32_alias, c0);
                }
                "deduplicated_pointer" => {
                    let s_a = raw_type_struct(b, [u32_ty]);
                    b.decorate(s_a, Decoration::Block, []);
                    decorate_offsets(b, s_a, &[(0, 0)]);
                    let s_b = raw_type_struct(b, [u32_ty]);
                    b.decorate(s_b, Decoration::Block, []);
                    decorate_offsets(b, s_b, &[(0, 0)]);
                    let ptr_a = b.type_pointer(None, StorageClass::StorageBuffer, s_a);
                    let ptr_b = b.type_pointer(None, StorageClass::StorageBuffer, s_b);
                    let sb_a = b.variable(ptr_a, None, StorageClass::StorageBuffer, None);
                    decorate_binding(b, sb_a, 0, 0);
                    iface.push(sb_a);
                    let _ = emit_copy_logical(b, ptr_b, sb_a);
                }
                "array_length_mismatch" => {
                    let c2 = b.constant_bit32(u32_ty, 2);
                    let c3 = b.constant_bit32(u32_ty, 3);
                    let src_arr = raw_type_array(b, u32_ty, c2);
                    let dst_arr = raw_type_array(b, u32_ty, c3);
                    let null_src = b.constant_null(src_arr);
                    let _ = emit_copy_logical(b, dst_arr, null_src);
                }
                "struct_arity_mismatch" => {
                    let src_s = raw_type_struct(b, [u32_ty]);
                    let dst_s = raw_type_struct(b, [u32_ty, u32_ty]);
                    let null_src = b.constant_null(src_s);
                    let _ = emit_copy_logical(b, dst_s, null_src);
                }
                "nested_element_mismatch" => {
                    let c2 = b.constant_bit32(u32_ty, 2);
                    let inner_arr = raw_type_array(b, u32_ty, c2);
                    let src_elem = raw_type_struct(b, [inner_arr]);
                    let dst_elem = raw_type_struct(b, [u32_ty]);
                    let src_arr = raw_type_array(b, src_elem, c2);
                    let dst_arr = raw_type_array(b, dst_elem, c2);
                    let null_src = b.constant_null(src_arr);
                    let _ = emit_copy_logical(b, dst_arr, null_src);
                }
                _ => unreachable!(),
            }
        });
        assert!(
            matches!(
                parse_spv(&bad_words),
                Err(naga::front::spv::Error::InvalidOperand)
            ),
            "case {bad_case} must fail with InvalidOperand"
        );
    }
}
