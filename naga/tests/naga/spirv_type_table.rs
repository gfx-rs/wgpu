#![cfg(feature = "spv-in")]

use naga::valid::{Capabilities, ModuleInfo, ValidationError, ValidationFlags, Validator};
use rspirv::binary::Assemble as _;
use rspirv::dr::{Builder, Instruction, Operand};
use rspirv::spirv::{
    AddressingModel, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl,
    MemoryModel, Op, StorageClass,
};

#[cfg(not(miri))]
#[track_caller]
fn validate_spirv_words(words: &[u32], environment: &str, context: &str) {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    let mut child = Command::new("spirv-val")
        .args(["--target-env", environment])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect(
            "Failed to execute spirv-val. It can be installed \
            by installing the Vulkan SDK and adding it to your path.",
        );
    let write_result = {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(bytemuck::cast_slice(words))
    };
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{context}: {}",
        String::from_utf8_lossy(&output.stderr),
    );
    if let Err(err) = write_result {
        panic!("{context}: failed to write SPIR-V module to spirv-val stdin: {err}");
    }
}

fn parse_spv(words: &[u32]) -> Result<naga::Module, naga::front::spv::Error> {
    naga::front::spv::parse_u8_slice(
        bytemuck::cast_slice(words),
        &naga::front::spv::Options::default(),
    )
}

fn validate_module(
    module: &naga::Module,
) -> Result<ModuleInfo, Box<naga::WithSpan<ValidationError>>> {
    Validator::new(ValidationFlags::all(), Capabilities::all()).validate(module)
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

fn raw_type_struct(b: &mut Builder, members: impl IntoIterator<Item = u32>) -> u32 {
    let id = b.id();
    let ops = members.into_iter().map(Operand::IdRef).collect();
    b.module_mut()
        .types_global_values
        .push(Instruction::new(Op::TypeStruct, None, Some(id), ops));
    id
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

fn decorate_matrix_member(
    b: &mut Builder,
    struct_id: u32,
    member: u32,
    row_major: bool,
    offset: u32,
    stride: u32,
) {
    let major = if row_major {
        Decoration::RowMajor
    } else {
        Decoration::ColMajor
    };
    b.member_decorate(struct_id, member, major, []);
    b.member_decorate(
        struct_id,
        member,
        Decoration::Offset,
        [Operand::LiteralBit32(offset)],
    );
    b.member_decorate(
        struct_id,
        member,
        Decoration::MatrixStride,
        [Operand::LiteralBit32(stride)],
    );
}

fn root_global_name(
    module: &naga::Module,
    expressions: &naga::Arena<naga::Expression>,
    mut expr: naga::Handle<naga::Expression>,
) -> Option<String> {
    loop {
        match expressions[expr] {
            naga::Expression::GlobalVariable(gv) => {
                return module.global_variables[gv].name.clone();
            }
            naga::Expression::Access { base, .. } | naga::Expression::AccessIndex { base, .. } => {
                expr = base
            }
            naga::Expression::Load { pointer } => expr = pointer,
            _ => return None,
        }
    }
}

fn transposed_global_names(module: &naga::Module) -> Vec<String> {
    let mut names: Vec<String> = module
        .functions
        .iter()
        .map(|(_, f)| &f.expressions)
        .chain(
            module
                .entry_points
                .iter()
                .map(|ep| &ep.function.expressions),
        )
        .flat_map(|exprs| {
            exprs.iter().filter_map(|(_, expr)| match *expr {
                naga::Expression::Math {
                    fun: naga::MathFunction::Transpose,
                    arg,
                    ..
                } => root_global_name(module, exprs, arg),
                _ => None,
            })
        })
        .collect();
    names.sort();
    names
}

fn count_named_types(module: &naga::Module, name: &str) -> usize {
    module
        .types
        .iter()
        .filter(|(_, ty)| ty.name.as_deref() == Some(name))
        .count()
}

#[test]
fn deduplicated_structs_preserve_row_major_metadata() {
    // 1. Both declaration orders of a `RowMajor` buffer struct vs an undecorated `Workgroup`
    //    struct that deduplicate to the same `Handle<Type>`.
    for buffer_first in [true, false] {
        let (mut b, void_ty, fn_ty) = new_compute_builder((1, 4));
        let f32_ty = b.type_float(32, None);
        let u32_ty = b.type_int(32, 0);
        let c0 = b.constant_bit32(u32_ty, 0);
        let vec4_ty = b.type_vector(f32_ty, 4);
        let mat4_ty = b.type_matrix(vec4_ty, 4);

        let mk_mat_struct = |b: &mut Builder| {
            let sid = raw_type_struct(b, [mat4_ty]);
            b.name(sid, "MatBlock");
            b.member_name(sid, 0, "m");
            sid
        };
        let (s_buf, s_wg) = if buffer_first {
            (mk_mat_struct(&mut b), mk_mat_struct(&mut b))
        } else {
            let sw = mk_mat_struct(&mut b);
            (mk_mat_struct(&mut b), sw)
        };
        b.decorate(s_buf, Decoration::Block, []);
        decorate_matrix_member(&mut b, s_buf, 0, true, 0, 16);

        let out_struct = b.type_struct([vec4_ty]);
        b.decorate(out_struct, Decoration::Block, []);
        b.member_decorate(
            out_struct,
            0,
            Decoration::Offset,
            [Operand::LiteralBit32(0)],
        );

        let ptr_sb_struct = b.type_pointer(None, StorageClass::StorageBuffer, s_buf);
        let ptr_sb_mat = b.type_pointer(None, StorageClass::StorageBuffer, mat4_ty);
        let ptr_wg_struct = b.type_pointer(None, StorageClass::Workgroup, s_wg);
        let ptr_wg_mat = b.type_pointer(None, StorageClass::Workgroup, mat4_ty);
        let ptr_out_struct = b.type_pointer(None, StorageClass::StorageBuffer, out_struct);
        let ptr_out_vec = b.type_pointer(None, StorageClass::StorageBuffer, vec4_ty);

        let in_buf = b.variable(ptr_sb_struct, None, StorageClass::StorageBuffer, None);
        b.name(in_buf, "in_buf");
        decorate_binding(&mut b, in_buf, 0, 0);
        b.decorate(in_buf, Decoration::NonWritable, []);
        let out_buf = b.variable(ptr_out_struct, None, StorageClass::StorageBuffer, None);
        decorate_binding(&mut b, out_buf, 0, 1);
        let wg_var = b.variable(ptr_wg_struct, None, StorageClass::Workgroup, None);
        b.name(wg_var, "wg_var");

        let main_fn = b
            .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
            .unwrap();
        b.begin_block(None).unwrap();
        let buf_mat_ptr = b.access_chain(ptr_sb_mat, None, in_buf, [c0]).unwrap();
        let buf_mat = b.load(mat4_ty, None, buf_mat_ptr, None, []).unwrap();
        let wg_mat_ptr = b.access_chain(ptr_wg_mat, None, wg_var, [c0]).unwrap();
        let wg_mat = b.load(mat4_ty, None, wg_mat_ptr, None, []).unwrap();
        let col_a = b.composite_extract(vec4_ty, None, buf_mat, [0]).unwrap();
        let col_b = b.composite_extract(vec4_ty, None, wg_mat, [0]).unwrap();
        let sum = b.f_add(vec4_ty, None, col_a, col_b).unwrap();
        let out_ptr = b.access_chain(ptr_out_vec, None, out_buf, [c0]).unwrap();
        b.store(out_ptr, sum, None, []).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        let words = finish_compute_entry(b, main_fn, [in_buf, out_buf, wg_var]);

        #[cfg(not(miri))]
        validate_spirv_words(
            &words,
            "vulkan1.2",
            "deduplicated RowMajor vs Workgroup struct",
        );

        let imported = parse_spv(&words).unwrap();
        validate_module(&imported).unwrap();
        assert_eq!(count_named_types(&imported, "MatBlock"), 1);
        assert_eq!(transposed_global_names(&imported), ["in_buf"]);
    }

    // 2. Nested deduplicated structs (`OuterRow -> InnerRow` vs `OuterCol -> InnerCol`) and
    //    deduplicated matrix-array structs (`RowMajor` vs `ColMajor`) in both declaration orders.
    for row_first in [true, false] {
        let (mut b, void_ty, fn_ty) = new_compute_builder((1, 4));
        let f32_ty = b.type_float(32, None);
        let u32_ty = b.type_int(32, 0);
        let c0 = b.constant_bit32(u32_ty, 0);
        let c2 = b.constant_bit32(u32_ty, 2);
        let vec4_ty = b.type_vector(f32_ty, 4);
        let mat4_ty = b.type_matrix(vec4_ty, 4);
        let mat4_arr_ty = b.type_array(mat4_ty, c2);
        b.decorate(
            mat4_arr_ty,
            Decoration::ArrayStride,
            [Operand::LiteralBit32(64)],
        );

        let mk_nested = |b: &mut Builder, row_major: bool| {
            let inner = raw_type_struct(b, [mat4_ty]);
            b.name(inner, "InnerMat");
            b.member_name(inner, 0, "m");
            decorate_matrix_member(b, inner, 0, row_major, 0, 16);

            let outer = raw_type_struct(b, [inner]);
            b.name(outer, "OuterMat");
            b.member_name(outer, 0, "inner");
            b.decorate(outer, Decoration::Block, []);
            b.member_decorate(outer, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
            outer
        };
        let mk_arr = |b: &mut Builder, row_major: bool| {
            let s = raw_type_struct(b, [mat4_arr_ty]);
            b.name(s, "MatArrBlock");
            b.member_name(s, 0, "mats");
            b.decorate(s, Decoration::Block, []);
            decorate_matrix_member(b, s, 0, row_major, 0, 16);
            s
        };

        let (outer_row, outer_col, arr_row, arr_col) = if row_first {
            (
                mk_nested(&mut b, true),
                mk_nested(&mut b, false),
                mk_arr(&mut b, true),
                mk_arr(&mut b, false),
            )
        } else {
            let oc = mk_nested(&mut b, false);
            let ac = mk_arr(&mut b, false);
            (mk_nested(&mut b, true), oc, mk_arr(&mut b, true), ac)
        };

        let out_struct = b.type_struct([vec4_ty]);
        b.decorate(out_struct, Decoration::Block, []);
        b.member_decorate(
            out_struct,
            0,
            Decoration::Offset,
            [Operand::LiteralBit32(0)],
        );

        let ptr_outer_row = b.type_pointer(None, StorageClass::StorageBuffer, outer_row);
        let ptr_outer_col = b.type_pointer(None, StorageClass::StorageBuffer, outer_col);
        let ptr_arr_row = b.type_pointer(None, StorageClass::StorageBuffer, arr_row);
        let ptr_arr_col = b.type_pointer(None, StorageClass::StorageBuffer, arr_col);
        let ptr_sb_mat = b.type_pointer(None, StorageClass::StorageBuffer, mat4_ty);
        let ptr_out_struct = b.type_pointer(None, StorageClass::StorageBuffer, out_struct);
        let ptr_out_vec = b.type_pointer(None, StorageClass::StorageBuffer, vec4_ty);

        let v_or = b.variable(ptr_outer_row, None, StorageClass::StorageBuffer, None);
        b.name(v_or, "outer_row");
        decorate_binding(&mut b, v_or, 0, 0);
        b.decorate(v_or, Decoration::NonWritable, []);
        let v_oc = b.variable(ptr_outer_col, None, StorageClass::StorageBuffer, None);
        b.name(v_oc, "outer_col");
        decorate_binding(&mut b, v_oc, 0, 1);
        b.decorate(v_oc, Decoration::NonWritable, []);
        let v_ar = b.variable(ptr_arr_row, None, StorageClass::StorageBuffer, None);
        b.name(v_ar, "arr_row");
        decorate_binding(&mut b, v_ar, 0, 2);
        b.decorate(v_ar, Decoration::NonWritable, []);
        let v_ac = b.variable(ptr_arr_col, None, StorageClass::StorageBuffer, None);
        b.name(v_ac, "arr_col");
        decorate_binding(&mut b, v_ac, 0, 3);
        b.decorate(v_ac, Decoration::NonWritable, []);
        let out_buf = b.variable(ptr_out_struct, None, StorageClass::StorageBuffer, None);
        decorate_binding(&mut b, out_buf, 0, 4);

        let main_fn = b
            .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
            .unwrap();
        b.begin_block(None).unwrap();
        let load_col0 = |b: &mut Builder, var: u32| {
            let p = b.access_chain(ptr_sb_mat, None, var, [c0, c0]).unwrap();
            let m = b.load(mat4_ty, None, p, None, []).unwrap();
            b.composite_extract(vec4_ty, None, m, [0]).unwrap()
        };
        let a = load_col0(&mut b, v_or);
        let c = load_col0(&mut b, v_oc);
        let d = load_col0(&mut b, v_ar);
        let e = load_col0(&mut b, v_ac);
        let s1 = b.f_add(vec4_ty, None, a, c).unwrap();
        let s2 = b.f_add(vec4_ty, None, d, e).unwrap();
        let sum = b.f_add(vec4_ty, None, s1, s2).unwrap();
        let out_ptr = b.access_chain(ptr_out_vec, None, out_buf, [c0]).unwrap();
        b.store(out_ptr, sum, None, []).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        let words = finish_compute_entry(b, main_fn, [v_or, v_oc, v_ar, v_ac, out_buf]);

        #[cfg(not(miri))]
        validate_spirv_words(
            &words,
            "vulkan1.2",
            "nested deduplicated RowMajor/ColMajor structs and matrix arrays",
        );

        let imported = parse_spv(&words).unwrap();
        validate_module(&imported).unwrap();
        assert_eq!(count_named_types(&imported, "InnerMat"), 1);
        assert_eq!(count_named_types(&imported, "OuterMat"), 1);
        assert_eq!(count_named_types(&imported, "MatArrBlock"), 1);
        assert_eq!(transposed_global_names(&imported), ["arr_row", "outer_row"]);
    }
}

#[test]
fn deduplicated_structs_preserve_buffer_block_and_storage_access() {
    // 1. Legacy `Uniform` + `BufferBlock` SSBOs (RO and RW) deduplicated against `Block` UBO and
    //    `Workgroup`, plus direct reuse of a `BufferBlock` struct ID in `Private` and `Function`
    //    (including `OpFunctionParameter` pointer types validated by `parse_type_pointer`).
    for ssbo_first in [true, false] {
        let (mut b, void_ty, fn_ty) = new_compute_builder((1, 3));
        let u32_ty = b.type_int(32, 0);
        let c0 = b.constant_bit32(u32_ty, 0);
        let vec4_ty = b.type_vector(u32_ty, 4);

        let mk_named = |b: &mut Builder| {
            let sid = raw_type_struct(b, [vec4_ty]);
            b.name(sid, "SharedPayload");
            b.member_name(sid, 0, "v");
            sid
        };
        let (s_ssbo, s_ubo, s_wg, s_ssbo_rw) = if ssbo_first {
            (
                mk_named(&mut b),
                mk_named(&mut b),
                mk_named(&mut b),
                mk_named(&mut b),
            )
        } else {
            let su = mk_named(&mut b);
            let sw = mk_named(&mut b);
            (mk_named(&mut b), su, sw, mk_named(&mut b))
        };
        b.decorate(s_ssbo, Decoration::BufferBlock, []);
        b.member_decorate(s_ssbo, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        b.member_decorate(s_ssbo, 0, Decoration::NonWritable, []);
        b.decorate(s_ssbo_rw, Decoration::BufferBlock, []);
        b.member_decorate(s_ssbo_rw, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        b.decorate(s_ubo, Decoration::Block, []);
        b.member_decorate(s_ubo, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);

        let ptr_ssbo = b.type_pointer(None, StorageClass::Uniform, s_ssbo);
        let ptr_ssbo_rw = b.type_pointer(None, StorageClass::Uniform, s_ssbo_rw);
        let ptr_priv = b.type_pointer(None, StorageClass::Private, s_ssbo_rw);
        let ptr_priv_v = b.type_pointer(None, StorageClass::Private, vec4_ty);
        let ptr_fn = b.type_pointer(None, StorageClass::Function, s_ssbo_rw);
        let ptr_fn_v = b.type_pointer(None, StorageClass::Function, vec4_ty);
        let ptr_ubo = b.type_pointer(None, StorageClass::Uniform, s_ubo);
        let ptr_ssbo_v = b.type_pointer(None, StorageClass::Uniform, vec4_ty);
        let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, s_wg);
        let ptr_wg_v = b.type_pointer(None, StorageClass::Workgroup, vec4_ty);
        let helper_fn_ty = b.type_function(vec4_ty, vec![ptr_priv, ptr_fn]);

        let ssbo_var = b.variable(ptr_ssbo, None, StorageClass::Uniform, None);
        b.name(ssbo_var, "ssbo_in");
        decorate_binding(&mut b, ssbo_var, 0, 0);
        let ubo_var = b.variable(ptr_ubo, None, StorageClass::Uniform, None);
        b.name(ubo_var, "ubo_in");
        decorate_binding(&mut b, ubo_var, 0, 1);
        let ssbo_rw_var = b.variable(ptr_ssbo_rw, None, StorageClass::Uniform, None);
        b.name(ssbo_rw_var, "ssbo_rw");
        decorate_binding(&mut b, ssbo_rw_var, 0, 2);
        let priv_var = b.variable(ptr_priv, None, StorageClass::Private, None);
        b.name(priv_var, "priv_buf");
        let wg_var = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
        b.name(wg_var, "wg_buf");

        let helper_fn = b
            .begin_function(vec4_ty, None, FunctionControl::NONE, helper_fn_ty)
            .unwrap();
        let p_priv = b.function_parameter(ptr_priv).unwrap();
        let p_fn = b.function_parameter(ptr_fn).unwrap();
        b.begin_block(None).unwrap();
        let pv = b.access_chain(ptr_priv_v, None, p_priv, [c0]).unwrap();
        let fv = b.access_chain(ptr_fn_v, None, p_fn, [c0]).unwrap();
        let p_val = b.load(vec4_ty, None, pv, None, []).unwrap();
        b.store(fv, p_val, None, []).unwrap();
        let r_val = b.load(vec4_ty, None, fv, None, []).unwrap();
        b.ret_value(r_val).unwrap();
        b.end_function().unwrap();

        let main_fn = b
            .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
            .unwrap();
        b.begin_block(None).unwrap();
        let fn_var = b.variable(ptr_fn, None, StorageClass::Function, None);
        let src_v = b.access_chain(ptr_ssbo_v, None, ssbo_var, [c0]).unwrap();
        let ubo_v = b.access_chain(ptr_ssbo_v, None, ubo_var, [c0]).unwrap();
        let priv_v = b.access_chain(ptr_priv_v, None, priv_var, [c0]).unwrap();
        let rw_v = b.access_chain(ptr_ssbo_v, None, ssbo_rw_var, [c0]).unwrap();
        let dst_v = b.access_chain(ptr_wg_v, None, wg_var, [c0]).unwrap();
        let a = b.load(vec4_ty, None, src_v, None, []).unwrap();
        let u = b.load(vec4_ty, None, ubo_v, None, []).unwrap();
        let sum = b.i_add(vec4_ty, None, a, u).unwrap();
        b.store(priv_v, sum, None, []).unwrap();
        let f_val = b
            .function_call(vec4_ty, None, helper_fn, [priv_var, fn_var])
            .unwrap();
        b.store(rw_v, f_val, None, []).unwrap();
        b.store(dst_v, f_val, None, []).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        let words = finish_compute_entry(b, main_fn, []);

        #[cfg(not(miri))]
        {
            validate_spirv_words(&words, "vulkan1.1", "BufferBlock vs Block UBO/Workgroup");
            validate_spirv_words(&words, "vulkan1.2", "BufferBlock vs Block UBO/Workgroup");
        }

        let imported = parse_spv(&words).unwrap();
        validate_module(&imported).unwrap();
        assert_eq!(count_named_types(&imported, "SharedPayload"), 1);
        let (shared_ty, _) = imported
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("SharedPayload"))
            .unwrap();
        for expected_space in [
            naga::AddressSpace::Storage {
                access: naga::StorageAccess::empty(),
            },
            naga::AddressSpace::Uniform,
            naga::AddressSpace::WorkGroup,
            naga::AddressSpace::Private,
            naga::AddressSpace::Function,
        ] {
            assert!(
                imported.types.iter().any(|(_, ty)| {
                    ty.inner
                        == naga::TypeInner::Pointer {
                            base: shared_ty,
                            space: expected_space,
                        }
                }),
                "missing Pointer space {expected_space:?} for SharedPayload"
            );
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
        assert_eq!(
            find_gv("ssbo_rw").space,
            naga::AddressSpace::Storage {
                access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE
            }
        );
        assert_eq!(find_gv("priv_buf").space, naga::AddressSpace::Private);
        assert_eq!(find_gv("ubo_in").space, naga::AddressSpace::Uniform);
        assert_eq!(find_gv("wg_buf").space, naga::AddressSpace::WorkGroup);
    }

    // 2. Legacy SPIR-V 1.0 `SPV_KHR_storage_buffer_storage_class` pattern (`StorageBuffer` with
    //    `BufferBlock` + member `NonWritable`, as in `shadow.spvasm`) deduplicated against RW
    //    `StorageBuffer` + `BufferBlock` and `Workgroup` in both declaration orders.
    for ro_first in [true, false] {
        let mut b = Builder::new();
        b.set_version(1, 0);
        b.capability(Capability::Shader);
        b.extension("SPV_KHR_storage_buffer_storage_class");
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let void_ty = b.type_void();
        let fn_ty = b.type_function(void_ty, vec![]);
        let u32_ty = b.type_int(32, 0);
        let c0 = b.constant_bit32(u32_ty, 0);

        let mk_named = |b: &mut Builder| {
            let sid = raw_type_struct(b, [u32_ty]);
            b.name(sid, "ShadowPayload");
            b.member_name(sid, 0, "x");
            sid
        };
        let (s_ro, s_rw, s_wg) = if ro_first {
            (mk_named(&mut b), mk_named(&mut b), mk_named(&mut b))
        } else {
            let srw = mk_named(&mut b);
            let swg = mk_named(&mut b);
            (mk_named(&mut b), srw, swg)
        };
        b.decorate(s_ro, Decoration::BufferBlock, []);
        b.member_decorate(s_ro, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        b.member_decorate(s_ro, 0, Decoration::NonWritable, []);
        b.decorate(s_rw, Decoration::BufferBlock, []);
        b.member_decorate(s_rw, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);

        let ptr_ro = b.type_pointer(None, StorageClass::StorageBuffer, s_ro);
        let ptr_rw = b.type_pointer(None, StorageClass::StorageBuffer, s_rw);
        let ptr_sb_u = b.type_pointer(None, StorageClass::StorageBuffer, u32_ty);
        let ptr_wg = b.type_pointer(None, StorageClass::Workgroup, s_wg);
        let ptr_wg_u = b.type_pointer(None, StorageClass::Workgroup, u32_ty);

        let ro_var = b.variable(ptr_ro, None, StorageClass::StorageBuffer, None);
        b.name(ro_var, "sb_ro");
        decorate_binding(&mut b, ro_var, 0, 0);
        let rw_var = b.variable(ptr_rw, None, StorageClass::StorageBuffer, None);
        b.name(rw_var, "sb_rw");
        decorate_binding(&mut b, rw_var, 0, 1);
        let wg_var = b.variable(ptr_wg, None, StorageClass::Workgroup, None);
        b.name(wg_var, "wg");

        let main_fn = b
            .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
            .unwrap();
        b.begin_block(None).unwrap();
        let ro_p = b.access_chain(ptr_sb_u, None, ro_var, [c0]).unwrap();
        let rw_p = b.access_chain(ptr_sb_u, None, rw_var, [c0]).unwrap();
        let wg_p = b.access_chain(ptr_wg_u, None, wg_var, [c0]).unwrap();
        let v = b.load(u32_ty, None, ro_p, None, []).unwrap();
        b.store(rw_p, v, None, []).unwrap();
        b.store(wg_p, v, None, []).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        let words = finish_compute_entry(b, main_fn, []);

        let imported = parse_spv(&words).unwrap();
        validate_module(&imported).unwrap();
        assert_eq!(count_named_types(&imported, "ShadowPayload"), 1);
        let find_gv = |name: &str| {
            imported
                .global_variables
                .iter()
                .find(|(_, gv)| gv.name.as_deref() == Some(name))
                .unwrap()
                .1
        };
        assert_eq!(
            find_gv("sb_ro").space,
            naga::AddressSpace::Storage {
                access: naga::StorageAccess::LOAD
            }
        );
        assert_eq!(
            find_gv("sb_rw").space,
            naga::AddressSpace::Storage {
                access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE
            }
        );
        assert_eq!(find_gv("wg").space, naga::AddressSpace::WorkGroup);
    }
}

#[test]
fn composite_extract_and_insert_on_deduplicated_nested_structs() {
    let (mut b, void_ty, fn_ty) = new_compute_builder((1, 4));
    let u32_ty = b.type_int(32, 0);
    let c0 = b.constant_bit32(u32_ty, 0);
    let c1 = b.constant_bit32(u32_ty, 1);
    let c2 = b.constant_bit32(u32_ty, 2);

    let mk_pair = |b: &mut Builder| {
        let inner = raw_type_struct(b, [u32_ty]);
        b.name(inner, "InnerVal");
        b.member_name(inner, 0, "x");
        let outer = raw_type_struct(b, [inner]);
        b.name(outer, "OuterVal");
        b.member_name(outer, 0, "inner");
        outer
    };
    let outer_a = mk_pair(&mut b);
    let outer_b = mk_pair(&mut b);

    let null_a = b.constant_null(outer_a);
    let null_b = b.constant_null(outer_b);

    let out_struct = b.type_struct([u32_ty]);
    b.decorate(out_struct, Decoration::Block, []);
    b.member_decorate(
        out_struct,
        0,
        Decoration::Offset,
        [Operand::LiteralBit32(0)],
    );
    let ptr_out = b.type_pointer(None, StorageClass::StorageBuffer, out_struct);
    let ptr_out_u = b.type_pointer(None, StorageClass::StorageBuffer, u32_ty);
    let out_var = b.variable(ptr_out, None, StorageClass::StorageBuffer, None);
    decorate_binding(&mut b, out_var, 0, 0);

    let main_fn = b
        .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let ins_a = b
        .composite_insert(outer_a, None, c1, null_a, [0, 0])
        .unwrap();
    let ins_b = b
        .composite_insert(outer_b, None, c2, null_b, [0, 0])
        .unwrap();
    let ext_a = b.composite_extract(u32_ty, None, ins_a, [0, 0]).unwrap();
    let ext_b = b.composite_extract(u32_ty, None, ins_b, [0, 0]).unwrap();
    let sum = b.i_add(u32_ty, None, ext_a, ext_b).unwrap();
    let out_p = b.access_chain(ptr_out_u, None, out_var, [c0]).unwrap();
    b.store(out_p, sum, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    let words = finish_compute_entry(b, main_fn, [out_var]);

    #[cfg(not(miri))]
    validate_spirv_words(
        &words,
        "vulkan1.2",
        "OpCompositeInsert/Extract on deduplicated nested structs",
    );

    let imported = parse_spv(&words).unwrap();
    validate_module(&imported).unwrap();
    assert_eq!(count_named_types(&imported, "InnerVal"), 1);
    assert_eq!(count_named_types(&imported, "OuterVal"), 1);
}

#[test]
fn nested_row_major_returns_error_instead_of_panicking() {
    // Malformed SPIR-V with `RowMajor` applied both to an outer struct member (which is itself
    // a struct) and to the inner matrix member must return `InvalidAccessType` rather than
    // panicking on a debug assertion.
    let (mut b, void_ty, fn_ty) = new_compute_builder((1, 4));
    let f32_ty = b.type_float(32, None);
    let u32_ty = b.type_int(32, 0);
    let c0 = b.constant_bit32(u32_ty, 0);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let mat4_ty = b.type_matrix(vec4_ty, 4);

    let inner = raw_type_struct(&mut b, [mat4_ty]);
    decorate_matrix_member(&mut b, inner, 0, true, 0, 16);
    let outer = raw_type_struct(&mut b, [inner]);
    b.decorate(outer, Decoration::Block, []);
    b.member_decorate(outer, 0, Decoration::RowMajor, []);
    b.member_decorate(outer, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);

    let ptr_outer = b.type_pointer(None, StorageClass::StorageBuffer, outer);
    let ptr_mat = b.type_pointer(None, StorageClass::StorageBuffer, mat4_ty);
    let var = b.variable(ptr_outer, None, StorageClass::StorageBuffer, None);
    decorate_binding(&mut b, var, 0, 0);

    let main_fn = b
        .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let _p = b.access_chain(ptr_mat, None, var, [c0, c0]).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    let words = finish_compute_entry(b, main_fn, [var]);

    assert!(matches!(
        parse_spv(&words),
        Err(naga::front::spv::Error::InvalidAccessType(_))
    ));
}
