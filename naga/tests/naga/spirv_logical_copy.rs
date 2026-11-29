#![cfg(feature = "spv-in")]

use naga::valid::{Capabilities, ValidationFlags, Validator};
use rspirv::binary::Assemble as _;
use rspirv::dr::{Builder, InsertPoint, Instruction, Operand};
use rspirv::spirv::{
    AddressingModel, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl,
    LoopControl, MemoryModel, Op, StorageClass,
};

use crate::validate_spirv_words as validate_words;

#[track_caller]
fn reexport_and_validate(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    environment: &str,
    context: &str,
) {
    #[cfg(spv_out)]
    {
        let words =
            naga::back::spv::write_vec(module, info, &naga::back::spv::Options::default(), None)
                .unwrap();
        validate_words(&words, environment, context);
    }
    #[cfg(not(spv_out))]
    let _ = (module, info, environment, context);
}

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

fn decorate_row_major(b: &mut Builder, struct_id: u32, member: u32, offset: u32, stride: u32) {
    decorate_offsets(b, struct_id, &[(member, offset)]);
    b.member_decorate(
        struct_id,
        member,
        Decoration::MatrixStride,
        [Operand::LiteralBit32(stride)],
    );
    b.member_decorate(struct_id, member, Decoration::RowMajor, []);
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
    let bytes: Vec<u8> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
    naga::front::spv::parse_u8_slice(&bytes, &naga::front::spv::Options::default())
}

fn validate_module(module: &naga::Module) -> Result<naga::valid::ModuleInfo, String> {
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(module)
        .map_err(|err| format!("{err:?}"))
}

#[test]
#[cfg_attr(miri, ignore)]
fn copy_logical_roundtrips_open_emitter_and_loop_spill() {
    let build_open_emitter_module = |version: (u8, u8)| -> Vec<u32> {
        build_single_block_compute(version, |b, iface| {
            let u32_ty = b.type_int(32, 0);
            let c0 = b.constant_bit32(u32_ty, 0);
            let c4 = b.constant_bit32(u32_ty, 4);
            let c5 = b.constant_bit32(u32_ty, 5);
            let c7 = b.constant_bit32(u32_ty, 7);
            let arr_explicit = b.type_array(u32_ty, c4);
            b.decorate(
                arr_explicit,
                Decoration::ArrayStride,
                [Operand::LiteralBit32(16)],
            );
            let arr_implicit = raw_type_array(b, u32_ty, c4);
            let src_const = b.constant_composite(arr_explicit, [c4, c5, c7, c4]);

            let out_struct = b.type_struct([u32_ty]);
            b.decorate(out_struct, Decoration::Block, []);
            decorate_offsets(b, out_struct, &[(0, 0)]);
            let ptr_sb_struct = b.type_pointer(None, StorageClass::StorageBuffer, out_struct);
            let ptr_sb_u32 = b.type_pointer(None, StorageClass::StorageBuffer, u32_ty);
            let out_var = b.variable(ptr_sb_struct, None, StorageClass::StorageBuffer, None);
            decorate_binding(b, out_var, 0, 0);
            if version >= (1, 4) {
                iface.push(out_var);
            }

            let pre_sum = b.i_add(u32_ty, None, c5, c7).unwrap();
            let copied_id = emit_copy_logical(b, arr_implicit, src_const);
            let elem1 = b.composite_extract(u32_ty, None, copied_id, [1]).unwrap();
            let total = b.i_add(u32_ty, None, pre_sum, elem1).unwrap();
            let out_ptr = b.access_chain(ptr_sb_u32, None, out_var, [c0]).unwrap();
            b.store(out_ptr, total, None, []).unwrap();
        })
    };

    // 1. Open emitter before array `OpCopyLogical` on SPIR-V 1.4, vs rejection on SPIR-V 1.3.
    let valid_14 = build_open_emitter_module((1, 4));
    validate_words(&valid_14, "vulkan1.2", "open emitter before OpCopyLogical");
    let imported = parse_spv(&valid_14).unwrap();
    let info = validate_module(&imported).unwrap();
    reexport_and_validate(&imported, &info, "vulkan1.0", "re-exported open-emitter");
    let parsed_13 = parse_spv(&build_open_emitter_module((1, 3)));
    assert!(
        matches!(
            parsed_13,
            Err(naga::front::spv::Error::UnsupportedInstruction(
                _,
                Op::CopyLogical
            ))
        ),
        "expected UnsupportedInstruction(CopyLogical) on SPIR-V 1.3, got {parsed_13:?}",
    );

    // 2. Cross-block dominance spill (`BodyFragment::Loop` -> merge block) alongside an active emitter.
    {
        let (mut b, void_ty, fn_ty) = new_compute_builder((1, 4));
        let u32_ty = b.type_int(32, 0);
        let c1 = b.constant_bit32(u32_ty, 1);
        let c2 = b.constant_bit32(u32_ty, 2);

        let arr_src = b.type_array(u32_ty, c2);
        b.decorate(
            arr_src,
            Decoration::ArrayStride,
            [Operand::LiteralBit32(16)],
        );
        let arr_dst = raw_type_array(&mut b, u32_ty, c2);
        let s_src = b.type_struct([arr_src, u32_ty]);
        b.decorate(s_src, Decoration::Block, []);
        decorate_offsets(&mut b, s_src, &[(0, 0), (1, 32)]);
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
        let info = validate_module(&imported).unwrap();
        // 2 dominance-spill locals (`loaded`, `copied_in_loop`) + 2 reused array scratch locals
        // (`arr_src`, `arr_dst`) + 1 reused `u32` loop-index local across both `OpCopyLogical`s.
        assert_eq!(
            imported
                .functions
                .iter()
                .next()
                .unwrap()
                .1
                .local_variables
                .len(),
            5
        );
        reexport_and_validate(&imported, &info, "vulkan1.0", "re-exported spill");
    }

    // 3. Array of padded array-free structs keeps a single whole-struct `Store` per
    //    element instead of scalarizing per field.
    {
        let words = build_single_block_compute((1, 4), |b, iface| {
            let u32_ty = b.type_int(32, 0);
            let c4 = b.constant_bit32(u32_ty, 4);
            let elem_src = b.type_struct([u32_ty, u32_ty, u32_ty]);
            decorate_offsets(b, elem_src, &[(0, 0), (1, 16), (2, 32)]);
            let elem_dst = raw_type_struct(b, [u32_ty, u32_ty, u32_ty]);
            let arr_src = b.type_array(elem_src, c4);
            b.decorate(
                arr_src,
                Decoration::ArrayStride,
                [Operand::LiteralBit32(48)],
            );
            let arr_dst = raw_type_array(b, elem_dst, c4);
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
        validate_words(&words, "vulkan1.2", "array of padded structs OpCopyLogical");
        let imported = parse_spv(&words).unwrap();
        let info = validate_module(&imported).unwrap();
        reexport_and_validate(
            &imported,
            &info,
            "vulkan1.0",
            "re-exported array of structs",
        );
        let (_, main_fn) = imported.functions.iter().next().unwrap();
        let loop_stores = main_fn
            .body
            .iter()
            .find_map(|stmt| match *stmt {
                naga::Statement::Loop { ref body, .. } => Some(
                    body.iter()
                        .filter(|s| matches!(**s, naga::Statement::Store { .. }))
                        .count(),
                ),
                _ => None,
            })
            .unwrap();
        assert_eq!(loop_stores, 1, "expected 1 struct Store per iteration");
    }

    // 3b. Array of mixed structs (`[inner_arr, flat_struct]`) descends by pointer (`4` locals
    //     total: 2 outer array locals + 2 `u32` index locals; `flat_struct` composes by value,
    //     while neither `Mixed` nor `inner_arr` allocates intermediate aggregate locals).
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
        let info = validate_module(&imported).unwrap();
        reexport_and_validate(&imported, &info, "vulkan1.0", "re-exported nested array");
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
        assert_eq!(main_fn.local_variables.len(), 4);
        assert!(main_fn.expressions.iter().any(
            |(_, expr)| matches!(*expr, naga::Expression::Compose { ty, .. } if ty == dst_flat_ty)
        ));
        assert!(!main_fn.expressions.iter().any(
            |(_, expr)| matches!(*expr, naga::Expression::Compose { ty, .. } if ty == dst_mixed_ty)
        ));
    }

    // 4. Deduplicated 4,100-member struct `OpCopyLogical` is an O(1) identity in Naga IR.
    let words = build_single_block_compute((1, 4), |b, iface| {
        let u32_ty = b.type_int(32, 0);
        let big_src = raw_type_struct(b, core::iter::repeat_n(u32_ty, 4100));
        b.decorate(big_src, Decoration::Block, []);
        for idx in 0..4100u32 {
            b.member_decorate(
                big_src,
                idx,
                Decoration::Offset,
                [Operand::LiteralBit32(idx * 4)],
            );
        }
        let big_dst = raw_type_struct(b, core::iter::repeat_n(u32_ty, 4100));
        let ptr_sb = b.type_pointer(None, StorageClass::StorageBuffer, big_src);
        let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, big_dst);
        let sb_in = b.variable(ptr_sb, None, StorageClass::StorageBuffer, None);
        decorate_binding(b, sb_in, 0, 0);
        b.decorate(sb_in, Decoration::NonWritable, []);
        let wg_out = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
        iface.extend([sb_in, wg_out]);

        let loaded = b.load(big_src, None, sb_in, None, []).unwrap();
        let copied = emit_copy_logical(b, big_dst, loaded);
        b.store(wg_out, copied, None, []).unwrap();
    });
    validate_words(&words, "vulkan1.2", "deduplicated 4100-member struct");
    let imported = parse_spv(&words).unwrap();
    assert!(
        imported
            .functions
            .iter()
            .next()
            .unwrap()
            .1
            .expressions
            .len()
            < 16
    );
    validate_module(&imported).unwrap();
}

#[test]
#[cfg_attr(miri, ignore)]
fn copy_logical_enforces_depth_and_node_budgets() {
    // 1. `source != target` unrolling enforces `MAX_LOGICAL_COPY_DEPTH = 64` (and flushes
    //    any open emitter before `OpUndef`), whereas deduplicated `source == target`
    //    composites lower in `O(1)` without artificial depth rejection.
    for (differing, depth, should_succeed) in
        [(true, 64usize, true), (true, 65, false), (false, 65, true)]
    {
        let words = build_single_block_compute((1, 4), |b, iface| {
            let u32_ty = b.type_int(32, 0);
            let mut src_ty = raw_type_struct(b, [u32_ty, u32_ty]);
            if differing {
                decorate_offsets(b, src_ty, &[(0, 0), (1, 16)]);
            }
            let mut dst_ty = raw_type_struct(b, [u32_ty, u32_ty]);
            for _ in 1..depth {
                src_ty = raw_type_struct(b, [src_ty]);
                dst_ty = raw_type_struct(b, [dst_ty]);
            }
            let c0 = b.constant_bit32(u32_ty, 0);
            let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, dst_ty);
            let wg_var = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
            iface.push(wg_var);
            let _ = b.i_add(u32_ty, None, c0, c0).unwrap();
            let src_val = b.undef(src_ty, None);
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
            validate_module(&parsed.unwrap()).unwrap();
        } else {
            assert!(
                matches!(parsed, Err(naga::front::spv::Error::UnsupportedType(_))),
                "differing={differing} depth={depth}: expected UnsupportedType, got {parsed:?}",
            );
        }
    }

    // 2. Diamond struct graphs exceeding `MAX_LOGICAL_COPY_NODES = 65_536` (`2^17 - 1`
    //    expanded pairs at 15 diamond levels) are rejected before unrolling `Compose` trees.
    let diamond_words = build_single_block_compute((1, 4), |b, iface| {
        let u32_ty = b.type_int(32, 0);
        let mut src_ty = raw_type_struct(b, [u32_ty, u32_ty]);
        decorate_offsets(b, src_ty, &[(0, 0), (1, 16)]);
        let mut dst_ty = raw_type_struct(b, [u32_ty, u32_ty]);
        for _ in 0..15 {
            src_ty = raw_type_struct(b, [src_ty, src_ty]);
            dst_ty = raw_type_struct(b, [dst_ty, dst_ty]);
        }
        let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, dst_ty);
        let wg_var = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
        iface.push(wg_var);
        let src_val = b.undef(src_ty, None);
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
#[cfg_attr(miri, ignore)]
fn copy_logical_rejects_incompatible_types_pointers_and_spec_arrays() {
    for case in [
        "struct_to_scalar",
        "same_spirv_type_id",
        "arr_len",
        "struct_len",
        "arr_vs_struct",
        "empty_same",
        "dedup_rt_struct",
        "ptr_local_var",
    ] {
        let words = build_single_block_compute((1, 4), |b, _| {
            let u32_ty = b.type_int(32, 0);
            let c2 = b.constant_bit32(u32_ty, 2);
            let c4 = b.constant_bit32(u32_ty, 4);
            let rt_arr = b.type_runtime_array(u32_ty);
            let s_a = raw_type_struct(b, [u32_ty, u32_ty]);
            decorate_offsets(b, s_a, &[(0, 0), (1, 16)]);
            let s_b = raw_type_struct(b, [u32_ty, u32_ty]);

            let (res_ty, src_val) = match case {
                "struct_to_scalar" => (u32_ty, b.undef(s_a, None)),
                "same_spirv_type_id" => (s_a, b.undef(s_a, None)),
                "arr_len" => {
                    let a2 = b.type_array(u32_ty, c2);
                    let a4 = b.type_array(u32_ty, c4);
                    (a4, b.undef(a2, None))
                }
                "struct_len" => {
                    let s1 = b.type_struct([u32_ty]);
                    (s_b, b.undef(s1, None))
                }
                "arr_vs_struct" => {
                    let a2 = b.type_array(u32_ty, c2);
                    (s_b, b.undef(a2, None))
                }
                "empty_same" => {
                    let e1 = raw_type_struct(b, []);
                    let e2 = raw_type_struct(b, []);
                    (e2, b.undef(e1, None))
                }
                "dedup_rt_struct" => {
                    let s = raw_type_struct(b, [u32_ty, rt_arr]);
                    let d = raw_type_struct(b, [u32_ty, rt_arr]);
                    (d, b.undef(s, None))
                }
                "ptr_local_var" => {
                    let p_a = b.type_pointer(None, StorageClass::Function, s_a);
                    let p_b = b.type_pointer(None, StorageClass::Function, s_b);
                    let v = b.variable(p_a, None, StorageClass::Function, None);
                    (p_b, v)
                }
                _ => unreachable!(),
            };
            let _ = emit_copy_logical(b, res_ty, src_val);
        });
        let parsed = parse_spv(&words);
        match case {
            "struct_to_scalar" | "same_spirv_type_id" | "arr_len" | "struct_len"
            | "arr_vs_struct" => assert!(
                matches!(parsed, Err(naga::front::spv::Error::InvalidOperand)),
                "case {case} expected InvalidOperand, got {parsed:?}",
            ),
            _ => assert!(
                matches!(parsed, Err(naga::front::spv::Error::UnsupportedType(_))),
                "case {case} expected UnsupportedType, got {parsed:?}",
            ),
        }
    }

    // `OpSpecConstant` (`SpecId`) array length is rejected with `Error::InvalidArraySize`.
    let mut spec_len_id = 0;
    let spec_words = build_single_block_compute((1, 4), |b, _| {
        let u32_ty = b.type_int(32, 0);
        let spec_len = b.spec_constant_bit32(u32_ty, 4);
        spec_len_id = spec_len;
        b.decorate(spec_len, Decoration::SpecId, [Operand::LiteralBit32(0)]);
        let arr_src = b.type_array(u32_ty, spec_len);
        b.decorate(
            arr_src,
            Decoration::ArrayStride,
            [Operand::LiteralBit32(16)],
        );
        let arr_dst = raw_type_array(b, u32_ty, spec_len);
        let undef_src = b.undef(arr_src, None);
        let _ = emit_copy_logical(b, arr_dst, undef_src);
    });
    validate_words(
        &spec_words,
        "vulkan1.2",
        "OpSpecConstant array OpCopyLogical",
    );
    let spec_parsed = parse_spv(&spec_words);
    assert!(
        matches!(
            spec_parsed,
            Err(naga::front::spv::Error::InvalidArraySize(id)) if id == spec_len_id
        ),
        "expected InvalidArraySize(%{spec_len_id}), got {spec_parsed:?}",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn deduplicated_structs_preserve_row_major_and_buffer_block_metadata() {
    // 1. Both declaration orders of `RowMajor` buffer struct vs undecorated `Workgroup` struct.
    for buffer_first in [true, false] {
        let words = build_single_block_compute((1, 4), |b, iface| {
            let f32_ty = b.type_float(32, None);
            let u32_ty = b.type_int(32, 0);
            let c0 = b.constant_bit32(u32_ty, 0);
            let vec4_ty = b.type_vector(f32_ty, 4);
            let mat4_ty = b.type_matrix(vec4_ty, 4);

            let (s_buf, s_wg) = if buffer_first {
                (raw_type_struct(b, [mat4_ty]), raw_type_struct(b, [mat4_ty]))
            } else {
                let sw = raw_type_struct(b, [mat4_ty]);
                (raw_type_struct(b, [mat4_ty]), sw)
            };
            b.decorate(s_buf, Decoration::Block, []);
            decorate_row_major(b, s_buf, 0, 0, 16);

            let out_struct = b.type_struct([vec4_ty]);
            b.decorate(out_struct, Decoration::Block, []);
            decorate_offsets(b, out_struct, &[(0, 0)]);

            let ptr_sb_struct = b.type_pointer(None, StorageClass::StorageBuffer, s_buf);
            let ptr_sb_mat = b.type_pointer(None, StorageClass::StorageBuffer, mat4_ty);
            let ptr_wg_struct = b.type_pointer(None, StorageClass::Workgroup, s_wg);
            let ptr_wg_mat = b.type_pointer(None, StorageClass::Workgroup, mat4_ty);
            let ptr_out_struct = b.type_pointer(None, StorageClass::StorageBuffer, out_struct);
            let ptr_out_vec = b.type_pointer(None, StorageClass::StorageBuffer, vec4_ty);

            let in_buf = b.variable(ptr_sb_struct, None, StorageClass::StorageBuffer, None);
            decorate_binding(b, in_buf, 0, 0);
            b.decorate(in_buf, Decoration::NonWritable, []);
            let out_buf = b.variable(ptr_out_struct, None, StorageClass::StorageBuffer, None);
            decorate_binding(b, out_buf, 0, 1);
            let wg_var = b.variable(ptr_wg_struct, None, StorageClass::Workgroup, None);
            iface.extend([in_buf, out_buf, wg_var]);

            let buf_mat_ptr = b.access_chain(ptr_sb_mat, None, in_buf, [c0]).unwrap();
            let buf_mat = b.load(mat4_ty, None, buf_mat_ptr, None, []).unwrap();
            let wg_mat_ptr = b.access_chain(ptr_wg_mat, None, wg_var, [c0]).unwrap();
            let wg_mat = b.load(mat4_ty, None, wg_mat_ptr, None, []).unwrap();
            let col_a = b.composite_extract(vec4_ty, None, buf_mat, [0]).unwrap();
            let col_b = b.composite_extract(vec4_ty, None, wg_mat, [0]).unwrap();
            let sum = b.f_add(vec4_ty, None, col_a, col_b).unwrap();
            let out_ptr = b.access_chain(ptr_out_vec, None, out_buf, [c0]).unwrap();
            b.store(out_ptr, sum, None, []).unwrap();
        });
        validate_words(
            &words,
            "vulkan1.2",
            "deduplicated RowMajor vs Workgroup struct",
        );
        let imported = parse_spv(&words).unwrap();
        validate_module(&imported).unwrap();

        let transpose_count = imported
            .functions
            .iter()
            .flat_map(|(_, f)| f.expressions.iter())
            .filter(|(_, expr)| {
                matches!(
                    **expr,
                    naga::Expression::Math {
                        fun: naga::MathFunction::Transpose,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(transpose_count, 1);
    }

    // 1b. Valid 2D array of `RowMajor` matrices and `OpCopyObject` on a `RowMajor` matrix
    //     pointer preserve `LookupLoadOverride` (`Pending` -> `Pending` -> `Loaded(Transpose)`).
    {
        let words = build_single_block_compute((1, 4), |b, iface| {
            let f32_ty = b.type_float(32, None);
            let u32_ty = b.type_int(32, 0);
            let c0 = b.constant_bit32(u32_ty, 0);
            let c1 = b.constant_bit32(u32_ty, 1);
            let c2 = b.constant_bit32(u32_ty, 2);
            let vec2_ty = b.type_vector(f32_ty, 2);
            let mat2_ty = b.type_matrix(vec2_ty, 2);
            let arr1d = b.type_array(mat2_ty, c2);
            b.decorate(arr1d, Decoration::ArrayStride, [Operand::LiteralBit32(16)]);
            let arr2d = b.type_array(arr1d, c2);
            b.decorate(arr2d, Decoration::ArrayStride, [Operand::LiteralBit32(32)]);
            let s_buf = b.type_struct([arr2d]);
            b.decorate(s_buf, Decoration::Block, []);
            decorate_row_major(b, s_buf, 0, 0, 8);

            let out_struct = b.type_struct([vec2_ty]);
            b.decorate(out_struct, Decoration::Block, []);
            decorate_offsets(b, out_struct, &[(0, 0)]);

            let ptr_sb_struct = b.type_pointer(None, StorageClass::StorageBuffer, s_buf);
            let ptr_sb_mat = b.type_pointer(None, StorageClass::StorageBuffer, mat2_ty);
            let ptr_out_struct = b.type_pointer(None, StorageClass::StorageBuffer, out_struct);
            let ptr_out_vec = b.type_pointer(None, StorageClass::StorageBuffer, vec2_ty);

            let in_buf = b.variable(ptr_sb_struct, None, StorageClass::StorageBuffer, None);
            decorate_binding(b, in_buf, 0, 0);
            b.decorate(in_buf, Decoration::NonWritable, []);
            let out_buf = b.variable(ptr_out_struct, None, StorageClass::StorageBuffer, None);
            decorate_binding(b, out_buf, 0, 1);
            iface.extend([in_buf, out_buf]);

            let mat_ptr = b
                .access_chain(ptr_sb_mat, None, in_buf, [c0, c1, c0])
                .unwrap();
            let copied_ptr = b.copy_object(ptr_sb_mat, None, mat_ptr).unwrap();
            let loaded_mat = b.load(mat2_ty, None, copied_ptr, None, []).unwrap();
            let col0 = b.composite_extract(vec2_ty, None, loaded_mat, [0]).unwrap();
            let out_ptr = b.access_chain(ptr_out_vec, None, out_buf, [c0]).unwrap();
            b.store(out_ptr, col0, None, []).unwrap();
        });
        validate_words(
            &words,
            "vulkan1.2",
            "2D RowMajor matrix array + OpCopyObject load",
        );
        let imported = parse_spv(&words).unwrap();
        validate_module(&imported).unwrap();
        let exprs = &imported.functions.iter().next().unwrap().1.expressions;
        let load_count = exprs
            .iter()
            .filter(|(_, e)| matches!(**e, naga::Expression::Load { .. }))
            .count();
        assert_eq!(load_count, 1);
        let transposes: Vec<_> = exprs
            .iter()
            .filter_map(|(h, expr)| match *expr {
                naga::Expression::Math {
                    fun: naga::MathFunction::Transpose,
                    ..
                } => Some(h),
                _ => None,
            })
            .collect();
        let [transpose_h] = *transposes else {
            panic!("expected 1 Transpose expression, got {}", transposes.len());
        };
        assert!(exprs.iter().any(|(_, expr)| matches!(
            *expr,
            naga::Expression::AccessIndex { base, index: 0 } if base == transpose_h
        )));
    }

    // 2. Legacy `Uniform` + `BufferBlock` SSBO struct deduplicated against `Block` UBO and
    //    `Workgroup`, plus a single `BufferBlock` struct shared across `Uniform`, `Private`,
    //    and `Function`.
    for ssbo_first in [true, false] {
        let words = build_single_block_compute((1, 3), |b, _| {
            let u32_ty = b.type_int(32, 0);
            let c0 = b.constant_bit32(u32_ty, 0);
            let vec4_ty = b.type_vector(u32_ty, 4);

            let mk_named = |b: &mut Builder| {
                let sid = raw_type_struct(b, [vec4_ty]);
                b.name(sid, "SharedPayload");
                b.member_name(sid, 0, "v");
                sid
            };
            let (s_ssbo, s_ubo, s_wg) = if ssbo_first {
                (mk_named(b), mk_named(b), mk_named(b))
            } else {
                let su = mk_named(b);
                let sw = mk_named(b);
                (mk_named(b), su, sw)
            };
            b.decorate(s_ssbo, Decoration::BufferBlock, []);
            decorate_offsets(b, s_ssbo, &[(0, 0)]);
            b.member_decorate(s_ssbo, 0, Decoration::NonWritable, []);
            b.decorate(s_ubo, Decoration::Block, []);
            decorate_offsets(b, s_ubo, &[(0, 0)]);

            let ptr_ssbo = b.type_pointer(None, StorageClass::Uniform, s_ssbo);
            let ptr_ubo = b.type_pointer(None, StorageClass::Uniform, s_ubo);
            let ptr_ssbo_v = b.type_pointer(None, StorageClass::Uniform, vec4_ty);
            let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, s_wg);
            let ptr_wg_v = b.type_pointer(None, StorageClass::Workgroup, vec4_ty);
            let ptr_priv = b.type_pointer(None, StorageClass::Private, s_ssbo);
            let ptr_priv_v = b.type_pointer(None, StorageClass::Private, vec4_ty);
            let ptr_fn = b.type_pointer(None, StorageClass::Function, s_ssbo);
            let ptr_fn_v = b.type_pointer(None, StorageClass::Function, vec4_ty);

            let null_ssbo = b.constant_null(s_ssbo);
            let ssbo_var = b.variable(ptr_ssbo, None, StorageClass::Uniform, None);
            b.name(ssbo_var, "ssbo_in");
            decorate_binding(b, ssbo_var, 0, 0);
            let ubo_var = b.variable(ptr_ubo, None, StorageClass::Uniform, None);
            b.name(ubo_var, "ubo_in");
            decorate_binding(b, ubo_var, 0, 1);
            let wg_var = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
            b.name(wg_var, "wg_buf");
            let priv_var = b.variable(ptr_priv, None, StorageClass::Private, Some(null_ssbo));
            b.name(priv_var, "priv_buf");

            let fn_var = b.variable(ptr_fn, None, StorageClass::Function, Some(null_ssbo));
            let src_v = b.access_chain(ptr_ssbo_v, None, ssbo_var, [c0]).unwrap();
            let ubo_v = b.access_chain(ptr_ssbo_v, None, ubo_var, [c0]).unwrap();
            let priv_v = b.access_chain(ptr_priv_v, None, priv_var, [c0]).unwrap();
            let fn_v = b.access_chain(ptr_fn_v, None, fn_var, [c0]).unwrap();
            let dst_v = b.access_chain(ptr_wg_v, None, wg_var, [c0]).unwrap();
            let a = b.load(vec4_ty, None, src_v, None, []).unwrap();
            let u = b.load(vec4_ty, None, ubo_v, None, []).unwrap();
            let p = b.load(vec4_ty, None, priv_v, None, []).unwrap();
            let f = b.load(vec4_ty, None, fn_v, None, []).unwrap();
            let sum0 = b.i_add(vec4_ty, None, a, u).unwrap();
            let sum1 = b.i_add(vec4_ty, None, sum0, p).unwrap();
            let sum = b.i_add(vec4_ty, None, sum1, f).unwrap();
            b.store(dst_v, sum, None, []).unwrap();
        });
        validate_words(
            &words,
            "vulkan1.1",
            "BufferBlock vs Block UBO/Workgroup/Private/Fn",
        );
        let imported = parse_spv(&words).unwrap();
        let info = validate_module(&imported).unwrap();
        let shared_payloads: Vec<_> = imported
            .types
            .iter()
            .filter_map(|(h, ty)| (ty.name.as_deref() == Some("SharedPayload")).then_some(h))
            .collect();
        let [shared_payload] = *shared_payloads else {
            panic!(
                "expected 1 SharedPayload type, got {}",
                shared_payloads.len()
            );
        };
        for expected_space in [naga::AddressSpace::Private, naga::AddressSpace::Function] {
            assert!(imported.types.iter().any(|(_, ty)| {
                ty.inner
                    == naga::TypeInner::Pointer {
                        base: shared_payload,
                        space: expected_space,
                    }
            }));
        }
        let find_gv = |name: &str| {
            imported
                .global_variables
                .iter()
                .find(|(_, gv)| gv.name.as_deref() == Some(name))
                .unwrap()
                .1
        };
        assert_eq!(
            find_gv("ssbo_in").space,
            naga::AddressSpace::Storage {
                access: naga::StorageAccess::LOAD
            }
        );
        assert_eq!(find_gv("ubo_in").space, naga::AddressSpace::Uniform);
        assert_eq!(find_gv("wg_buf").space, naga::AddressSpace::WorkGroup);
        assert_eq!(find_gv("priv_buf").space, naga::AddressSpace::Private);
        assert!(find_gv("priv_buf").init.is_some());
        reexport_and_validate(&imported, &info, "vulkan1.0", "re-exported BufferBlock");
    }

    // 3. `OpCopyLogical` (both destination and source sides, including transitive array/struct
    //    containers) and aggregate `OpLoad` (both `LookupLoadOverride::Pending` member chains and
    //    direct struct loads) on `RowMajor`-decorated composites are rejected.
    for case in [
        "dst_struct",
        "src_struct",
        "transitive_array",
        "transitive_outer_struct",
        "pending_member_load",
        "pending_2d_subarray_load",
        "copy_object_pending_load",
        "direct_struct_load",
    ] {
        let words = build_single_block_compute((1, 4), |b, iface| {
            let f32_ty = b.type_float(32, None);
            let u32_ty = b.type_int(32, 0);
            let c0 = b.constant_bit32(u32_ty, 0);
            let c2 = b.constant_bit32(u32_ty, 2);
            let vec2_ty = b.type_vector(f32_ty, 2);
            let mat2_ty = b.type_matrix(vec2_ty, 2);
            let arr_mat_buf = b.type_array(mat2_ty, c2);
            b.decorate(
                arr_mat_buf,
                Decoration::ArrayStride,
                [Operand::LiteralBit32(16)],
            );
            let arr_mat_wg = raw_type_array(b, mat2_ty, c2);
            let rm_struct = b.type_struct([arr_mat_buf]);
            decorate_row_major(b, rm_struct, 0, 0, 8);
            let sb_block = raw_type_struct(b, [rm_struct]);
            b.decorate(sb_block, Decoration::Block, []);
            decorate_offsets(b, sb_block, &[(0, 0)]);
            let wg_struct = raw_type_struct(b, [arr_mat_wg]);

            let ptr_sb_block = b.type_pointer(None, StorageClass::StorageBuffer, sb_block);
            let ptr_sb_rm = b.type_pointer(None, StorageClass::StorageBuffer, rm_struct);
            let ptr_sb_arr = b.type_pointer(None, StorageClass::StorageBuffer, arr_mat_buf);
            let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, wg_struct);
            let sb_var = b.variable(ptr_sb_block, None, StorageClass::StorageBuffer, None);
            decorate_binding(b, sb_var, 0, 0);
            let wg_var = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
            iface.extend([sb_var, wg_var]);

            match case {
                "dst_struct" => {
                    let v = b.load(wg_struct, None, wg_var, None, []).unwrap();
                    let _ = emit_copy_logical(b, rm_struct, v);
                }
                "src_struct" => {
                    let v = b.undef(rm_struct, None);
                    let _ = emit_copy_logical(b, wg_struct, v);
                }
                "transitive_array" => {
                    let arr_rm = raw_type_array(b, rm_struct, c2);
                    b.decorate(arr_rm, Decoration::ArrayStride, [Operand::LiteralBit32(32)]);
                    let arr_block = raw_type_struct(b, [arr_rm]);
                    b.decorate(arr_block, Decoration::Block, []);
                    decorate_offsets(b, arr_block, &[(0, 0)]);
                    let ptr_arr_block =
                        b.type_pointer(None, StorageClass::StorageBuffer, arr_block);
                    let sb_arr = b.variable(ptr_arr_block, None, StorageClass::StorageBuffer, None);
                    decorate_binding(b, sb_arr, 0, 1);
                    iface.push(sb_arr);
                    let arr_wg = raw_type_array(b, wg_struct, c2);
                    let v = b.undef(arr_rm, None);
                    let _ = emit_copy_logical(b, arr_wg, v);
                }
                "transitive_outer_struct" => {
                    let outer_rm = raw_type_struct(b, [rm_struct]);
                    decorate_offsets(b, outer_rm, &[(0, 0)]);
                    let outer_block = raw_type_struct(b, [outer_rm]);
                    b.decorate(outer_block, Decoration::Block, []);
                    decorate_offsets(b, outer_block, &[(0, 0)]);
                    let ptr_outer_block =
                        b.type_pointer(None, StorageClass::StorageBuffer, outer_block);
                    let sb_outer =
                        b.variable(ptr_outer_block, None, StorageClass::StorageBuffer, None);
                    decorate_binding(b, sb_outer, 0, 1);
                    iface.push(sb_outer);
                    let outer_wg = raw_type_struct(b, [wg_struct]);
                    let v = b.undef(outer_rm, None);
                    let _ = emit_copy_logical(b, outer_wg, v);
                }
                "pending_member_load" => {
                    let p = b.access_chain(ptr_sb_arr, None, sb_var, [c0, c0]).unwrap();
                    let _ = b.load(arr_mat_buf, None, p, None, []).unwrap();
                }
                "pending_2d_subarray_load" => {
                    let arr2d_buf = b.type_array(arr_mat_buf, c2);
                    b.decorate(
                        arr2d_buf,
                        Decoration::ArrayStride,
                        [Operand::LiteralBit32(32)],
                    );
                    let rm_2d = b.type_struct([arr2d_buf]);
                    b.decorate(rm_2d, Decoration::Block, []);
                    decorate_row_major(b, rm_2d, 0, 0, 8);
                    let ptr_sb_2d = b.type_pointer(None, StorageClass::StorageBuffer, rm_2d);
                    let sb_2d = b.variable(ptr_sb_2d, None, StorageClass::StorageBuffer, None);
                    decorate_binding(b, sb_2d, 0, 2);
                    iface.push(sb_2d);
                    let p = b.access_chain(ptr_sb_arr, None, sb_2d, [c0, c0]).unwrap();
                    let _ = b.load(arr_mat_buf, None, p, None, []).unwrap();
                }
                "copy_object_pending_load" => {
                    let p = b.access_chain(ptr_sb_arr, None, sb_var, [c0, c0]).unwrap();
                    let p_copy = b.copy_object(ptr_sb_arr, None, p).unwrap();
                    let _ = b.load(arr_mat_buf, None, p_copy, None, []).unwrap();
                }
                "direct_struct_load" => {
                    let p = b.access_chain(ptr_sb_rm, None, sb_var, [c0]).unwrap();
                    let _ = b.load(rm_struct, None, p, None, []).unwrap();
                }
                _ => unreachable!(),
            }
        });
        validate_words(&words, "vulkan1.2", &format!("RowMajor case {case}"));
        let parsed = parse_spv(&words);
        assert!(
            matches!(parsed, Err(naga::front::spv::Error::UnsupportedType(_))),
            "RowMajor case {case} expected UnsupportedType, got {parsed:?}"
        );
    }
}

#[test]
fn workgroup_null_initializer_folds_to_none_while_rejecting_invalid_initializers() {
    for (case, target_env) in [
        ("valid_const_null", "vulkan1.2"),
        ("reject_nonzero_const", "spv1.4"),
    ] {
        let (mut b, void_ty, fn_ty) = new_compute_builder((1, 4));
        let u32_ty = b.type_int(32, 0);
        let s_a = raw_type_struct(&mut b, [u32_ty]);
        let ptr_var = b.type_pointer(None, StorageClass::Workgroup, s_a);
        let init_id = match case {
            "valid_const_null" => b.constant_null(s_a),
            "reject_nonzero_const" => {
                let c1 = b.constant_bit32(u32_ty, 1);
                b.constant_composite(s_a, [c1])
            }
            _ => unreachable!(),
        };
        let gv = b.variable(ptr_var, None, StorageClass::Workgroup, Some(init_id));
        let main_fn = b
            .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
            .unwrap();
        b.begin_block(None).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        let words = finish_compute_entry(b, main_fn, [gv]);

        #[cfg(not(miri))]
        validate_words(&words, target_env, &format!("Workgroup initializer {case}"));
        #[cfg(miri)]
        let _ = target_env;
        let imported = parse_spv(&words).unwrap();
        let validated =
            Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&imported);
        if case == "valid_const_null" {
            let info = validated.unwrap();
            assert!(imported
                .global_variables
                .iter()
                .all(|(_, gv)| gv.init.is_none()));
            assert!(imported
                .global_expressions
                .iter()
                .all(|(_, expr)| !matches!(*expr, naga::Expression::Constant(_))));
            #[cfg(not(miri))]
            reexport_and_validate(&imported, &info, "vulkan1.0", "re-exported Workgroup null");
            #[cfg(miri)]
            let _ = info;
        } else {
            let (_, gv) = imported.global_variables.iter().next().unwrap();
            assert!(gv.init.is_some());
            let err = validated.unwrap_err();
            assert!(
                matches!(
                    err.as_inner(),
                    naga::valid::ValidationError::GlobalVariable {
                        source: naga::valid::GlobalVariableError::InitializerNotAllowed(_),
                        ..
                    }
                ),
                "case {case}: expected InitializerNotAllowed, got {err:?}",
            );
        }
    }
}
