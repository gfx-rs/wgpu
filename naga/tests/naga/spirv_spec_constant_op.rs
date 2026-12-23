#![cfg(all(feature = "spv-in", feature = "wgsl-out"))]

use naga::back::pipeline_constants::{process_overrides, PipelineConstantError};
use naga::back::PipelineConstants;
use naga::compact::{compact, KeepUnused};
use naga::front::spv;
use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};
use rspirv::binary::Assemble;
use rspirv::dr::{self, Builder, Operand};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn spec_op(
    b: &mut Builder,
    result_type: spirv::Word,
    opcode: spirv::Op,
    operands: impl IntoIterator<Item = Operand>,
) -> spirv::Word {
    let id = b.id();
    let mut ops = vec![Operand::LiteralSpecConstantOpInteger(opcode)];
    ops.extend(operands);
    let inst = dr::Instruction::new(spirv::Op::SpecConstantOp, Some(result_type), Some(id), ops);
    b.module_mut().types_global_values.push(inst);
    id
}

fn new_compute_builder() -> Builder {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    b
}

fn new_compute_builder_v14() -> Builder {
    let mut b = Builder::new();
    b.set_version(1, 4);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    b
}

fn add_storage_output_var(
    b: &mut Builder,
    value_ty: spirv::Word,
    binding: u32,
) -> (spirv::Word, spirv::Word) {
    let struct_ty = b.type_struct([value_ty]);
    b.decorate(struct_ty, spirv::Decoration::Block, []);
    b.member_decorate(
        struct_ty,
        0,
        spirv::Decoration::Offset,
        [Operand::LiteralBit32(0)],
    );
    let ptr_struct = b.type_pointer(None, spirv::StorageClass::StorageBuffer, struct_ty);
    let var = b.variable(ptr_struct, None, spirv::StorageClass::StorageBuffer, None);
    b.decorate(
        var,
        spirv::Decoration::DescriptorSet,
        [Operand::LiteralBit32(0)],
    );
    b.decorate(
        var,
        spirv::Decoration::Binding,
        [Operand::LiteralBit32(binding)],
    );
    let ptr_val = b.type_pointer(None, spirv::StorageClass::StorageBuffer, value_ty);
    (var, ptr_val)
}

fn parse_and_validate(b: Builder) -> (naga::Module, ModuleInfo) {
    let bytes = words_to_bytes(&b.module().assemble());
    let module =
        spv::parse_u8_slice(&bytes, &spv::Options::default()).expect("SPIR-V parsing failed");
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator.validate(&module).expect("validation failed");

    let mut compacted = module.clone();
    compact(&mut compacted, KeepUnused::No);
    validator
        .validate(&compacted)
        .expect("post-compaction validation failed");

    (module, info)
}

fn write_wgsl(module: &naga::Module, info: &ModuleInfo) -> String {
    naga::back::wgsl::write_string(module, info, naga::back::wgsl::WriterFlags::empty())
        .expect("WGSL output failed")
}

fn roundtrip_wgsl(module: &naga::Module, info: &ModuleInfo) -> String {
    let wgsl = write_wgsl(module, info);
    #[cfg(feature = "wgsl-in")]
    {
        let reparsed = naga::front::wgsl::parse_str(&wgsl)
            .unwrap_or_else(|err| panic!("reparsing WGSL failed: {err}\n{wgsl}"));
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&reparsed)
            .unwrap_or_else(|err| panic!("revalidating reparsed WGSL failed: {err}\n{wgsl}"));
    }
    wgsl
}

fn roundtrip_spv(module: &naga::Module, info: &ModuleInfo) {
    #[cfg(feature = "spv-out")]
    {
        let words =
            naga::back::spv::write_vec(module, info, &naga::back::spv::Options::default(), None)
                .expect("SPIR-V output failed");
        let bytes = words_to_bytes(&words);
        let reparsed = spv::parse_u8_slice(&bytes, &spv::Options::default())
            .expect("reparsing generated SPIR-V failed");
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&reparsed)
            .expect("revalidating generated SPIR-V failed");
    }
    #[cfg(not(feature = "spv-out"))]
    {
        let _ = (module, info);
    }
}

#[test]
fn slang_issue_4324_repro() {
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let u32_ty = b.type_int(32, 0);

    let k_bits = b.spec_constant_bit32(u32_ty, 8);
    b.name(k_bits, "kBits");
    b.decorate(
        k_bits,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );

    let u1 = b.constant_bit32(u32_ty, 1);
    let shifted = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::ShiftLeftLogical,
        [Operand::IdRef(u1), Operand::IdRef(k_bits)],
    );
    let mask = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::ISub,
        [Operand::IdRef(shifted), Operand::IdRef(u1)],
    );
    b.name(mask, "kMask");

    let (out_var, ptr_u32) = add_storage_output_var(&mut b, u32_ty, 0);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let ptr = b.access_chain(ptr_u32, None, out_var, [zero]).unwrap();
    b.store(ptr, mask, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);

    let pre_wgsl = roundtrip_wgsl(&module, &info);
    assert!(
        pre_wgsl.contains("@id(0) override kBits: u32 = 8u;"),
        "{pre_wgsl}"
    );

    // Default pipeline constants: (1u << 8u) - 1u == 255u.
    let (default_mod, default_info) =
        process_overrides(&module, &info, None, &PipelineConstants::default())
            .expect("default process_overrides failed");
    let default_wgsl = roundtrip_wgsl(&default_mod, &default_info);
    assert!(default_wgsl.contains("255u"), "{default_wgsl}");
    roundtrip_spv(&default_mod, &default_info);

    // Overridden kBits = 4: (1u << 4u) - 1u == 15u.
    let mut constants = PipelineConstants::default();
    constants.insert("0".to_string(), 4.0);
    let (overridden_mod, overridden_info) = process_overrides(&module, &info, None, &constants)
        .expect("overridden process_overrides failed");
    let overridden_wgsl = roundtrip_wgsl(&overridden_mod, &overridden_info);
    assert!(overridden_wgsl.contains("15u"), "{overridden_wgsl}");
    roundtrip_spv(&overridden_mod, &overridden_info);

    // OpSpecConstantOp with OpName must not be exposed as a pipeline-overridable constant.
    let mut bad_constants = PipelineConstants::default();
    bad_constants.insert("kMask".to_string(), 99.0);
    assert!(
        matches!(
            process_overrides(&module, &info, None, &bad_constants),
            Err(PipelineConstantError::NotFound(ref name)) if name == "kMask"
        ),
        "expected NotFound(\"kMask\")"
    );
}

#[test]
fn arithmetic_bitwise_shifts_smod_and_mixed_signs() {
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let i32_ty = b.type_int(32, 1);
    let u32_ty = b.type_int(32, 0);

    let spec_i = b.spec_constant_bit32(i32_ty, (-7i32) as u32);
    b.decorate(
        spec_i,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    let spec_u = b.spec_constant_bit32(u32_ty, 20);
    b.decorate(
        spec_u,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(1)],
    );

    let c_i3 = b.constant_bit32(i32_ty, 3);
    let c_i2 = b.constant_bit32(i32_ty, 2);
    let c_in7 = b.constant_bit32(i32_ty, (-7i32) as u32);
    let c_u5 = b.constant_bit32(u32_ty, 5);
    let c_u6 = b.constant_bit32(u32_ty, 6);
    let c_u3 = b.constant_bit32(u32_ty, 3);

    // Pure-const operations.
    let const_smod = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::SMod,
        [Operand::IdRef(c_in7), Operand::IdRef(c_i3)],
    ); // 2i
    let const_neg = spec_op(&mut b, i32_ty, spirv::Op::SNegate, [Operand::IdRef(c_i3)]); // -3i
    let const_not = spec_op(&mut b, u32_ty, spirv::Op::Not, [Operand::IdRef(c_u5)]); // !5u
    let const_mixed_add = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(c_u5), Operand::IdRef(c_i2)],
    ); // 7i
    let const_shift_signed_rhs = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::ShiftLeftLogical,
        [Operand::IdRef(c_u3), Operand::IdRef(c_i2)],
    ); // 12u

    // Override-dependent operations.
    let ov_smod = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::SMod,
        [Operand::IdRef(spec_i), Operand::IdRef(c_i3)],
    ); // default: SMod(-7, 3) = 2
    let ov_srem = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::SRem,
        [Operand::IdRef(spec_i), Operand::IdRef(c_i3)],
    ); // default: -1
    let ov_sdiv = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::SDiv,
        [Operand::IdRef(spec_i), Operand::IdRef(c_i3)],
    ); // default: -2
    let ov_sra = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::ShiftRightArithmetic,
        [Operand::IdRef(spec_i), Operand::IdRef(c_i2)],
    ); // default: -7 >> 2 = -2
    let ov_srl = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::ShiftRightLogical,
        [Operand::IdRef(spec_u), Operand::IdRef(c_i2)],
    ); // default: 20 >> 2 = 5
    let ov_udiv = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::UDiv,
        [Operand::IdRef(spec_u), Operand::IdRef(c_u6)],
    ); // default: 3
    let ov_umod = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::UMod,
        [Operand::IdRef(spec_u), Operand::IdRef(c_u6)],
    ); // default: 2
    let ov_mul = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::IMul,
        [Operand::IdRef(ov_udiv), Operand::IdRef(ov_srl)],
    ); // default: 15
    let ov_or = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::BitwiseOr,
        [Operand::IdRef(ov_mul), Operand::IdRef(ov_umod)],
    );
    let ov_and = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::BitwiseAnd,
        [Operand::IdRef(spec_u), Operand::IdRef(c_u6)],
    );
    let ov_bit = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::BitwiseXor,
        [Operand::IdRef(ov_or), Operand::IdRef(ov_and)],
    ); // (15 | 2) ^ (20 & 6) = 15 ^ 4 = 11
    let ov_i_sum1 = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(ov_smod), Operand::IdRef(ov_srem)],
    );
    let ov_i_sum2 = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(ov_sdiv), Operand::IdRef(ov_sra)],
    );
    let ov_i_sum = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(ov_i_sum1), Operand::IdRef(ov_i_sum2)],
    ); // 2 + (-1) + (-2) + (-2) = -3

    let (out_i_var, ptr_i) = add_storage_output_var(&mut b, i32_ty, 0);
    let (out_u_var, ptr_u) = add_storage_output_var(&mut b, u32_ty, 1);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let pi = b.access_chain(ptr_i, None, out_i_var, [zero]).unwrap();
    let sum_i1 = b.i_add(i32_ty, None, const_smod, const_neg).unwrap();
    let sum_i2 = b.i_add(i32_ty, None, sum_i1, const_mixed_add).unwrap();
    let sum_i3 = b.i_add(i32_ty, None, sum_i2, ov_i_sum).unwrap();
    b.store(pi, sum_i3, None, []).unwrap();

    let pu = b.access_chain(ptr_u, None, out_u_var, [zero]).unwrap();
    let sum_u1 = b
        .i_add(u32_ty, None, const_not, const_shift_signed_rhs)
        .unwrap();
    let sum_u2 = b.i_add(u32_ty, None, sum_u1, ov_bit).unwrap();
    b.store(pu, sum_u2, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);
    let _pre_wgsl = roundtrip_wgsl(&module, &info);

    // Default: sum_i = (2 + -3 + 7) + (-3) = 3i; sum_u = (!5u + 12u + 11u) = 17u.
    let (resolved, resolved_info) =
        process_overrides(&module, &info, None, &PipelineConstants::default())
            .expect("default process_overrides failed");
    let wgsl = roundtrip_wgsl(&resolved, &resolved_info);
    assert!(wgsl.contains("3i"), "{wgsl}");
    assert!(wgsl.contains("17u"), "{wgsl}");
    roundtrip_spv(&resolved, &resolved_info);

    // Override spec_i = 10, spec_u = 32:
    // ov_smod(10, 3)=1, ov_srem=1, ov_sdiv=3, ov_sra(10, 2)=2 => ov_i_sum=7 => total_i=6+7=13i
    // ov_srl(32, 2)=8, ov_udiv(32, 6)=5, ov_umod(32, 6)=2, ov_mul=40, (40|2)^(32&6)=42^0=42u
    // total_u = (!5u + 12u + 42u) = 48u.
    let mut constants = PipelineConstants::default();
    constants.insert("0".to_string(), 10.0);
    constants.insert("1".to_string(), 32.0);
    let (resolved2, resolved_info2) = process_overrides(&module, &info, None, &constants)
        .expect("overridden process_overrides failed");
    let wgsl2 = roundtrip_wgsl(&resolved2, &resolved_info2);
    assert!(wgsl2.contains("13i"), "{wgsl2}");
    assert!(wgsl2.contains("48u"), "{wgsl2}");
    roundtrip_spv(&resolved2, &resolved_info2);
}

#[test]
fn comparisons_logical_and_select() {
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let bool_ty = b.type_bool();
    let i32_ty = b.type_int(32, 1);
    let u32_ty = b.type_int(32, 0);

    let spec_flag = b.spec_constant_true(bool_ty);
    b.decorate(
        spec_flag,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    let spec_val = b.spec_constant_bit32(i32_ty, 5);
    b.decorate(
        spec_val,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(1)],
    );

    let c_false = b.constant_false(bool_ty);
    let c_i3 = b.constant_bit32(i32_ty, 3);
    let c_u10 = b.constant_bit32(u32_ty, 10);
    let c_u100 = b.constant_bit32(u32_ty, 100);
    let c_u200 = b.constant_bit32(u32_ty, 200);

    let not_flag = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::LogicalNot,
        [Operand::IdRef(spec_flag)],
    );
    let or_expr = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::LogicalOr,
        [Operand::IdRef(not_flag), Operand::IdRef(c_false)],
    );
    let eq_bool = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::LogicalEqual,
        [Operand::IdRef(or_expr), Operand::IdRef(c_false)],
    );
    let ne_bool = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::LogicalNotEqual,
        [Operand::IdRef(spec_flag), Operand::IdRef(c_false)],
    );

    let sgt = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::SGreaterThan,
        [Operand::IdRef(spec_val), Operand::IdRef(c_i3)],
    );
    let sge = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::SGreaterThanEqual,
        [Operand::IdRef(spec_val), Operand::IdRef(c_i3)],
    );
    let slt = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::SLessThan,
        [Operand::IdRef(c_i3), Operand::IdRef(spec_val)],
    );
    let sle = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::SLessThanEqual,
        [Operand::IdRef(c_i3), Operand::IdRef(spec_val)],
    );
    // Mixed signed/unsigned comparison operands.
    let ult = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::ULessThan,
        [Operand::IdRef(spec_val), Operand::IdRef(c_u10)],
    );
    let ule = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::ULessThanEqual,
        [Operand::IdRef(spec_val), Operand::IdRef(c_u10)],
    );
    let ugt = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::UGreaterThan,
        [Operand::IdRef(c_u10), Operand::IdRef(spec_val)],
    );
    let uge = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::UGreaterThanEqual,
        [Operand::IdRef(c_u10), Operand::IdRef(spec_val)],
    );
    let ieq = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::IEqual,
        [Operand::IdRef(spec_val), Operand::IdRef(spec_val)],
    );
    let int_ne = spec_op(
        &mut b,
        bool_ty,
        spirv::Op::INotEqual,
        [Operand::IdRef(spec_val), Operand::IdRef(c_i3)],
    );

    let all_cmp = [
        eq_bool, ne_bool, sgt, sge, slt, sle, ult, ule, ugt, uge, ieq, int_ne,
    ]
    .into_iter()
    .reduce(|acc, x| {
        spec_op(
            &mut b,
            bool_ty,
            spirv::Op::LogicalAnd,
            [Operand::IdRef(acc), Operand::IdRef(x)],
        )
    })
    .unwrap();

    let selected = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::Select,
        [
            Operand::IdRef(all_cmp),
            Operand::IdRef(c_u100),
            Operand::IdRef(c_u200),
        ],
    );

    let (out_var, ptr_u32) = add_storage_output_var(&mut b, u32_ty, 0);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let ptr = b.access_chain(ptr_u32, None, out_var, [zero]).unwrap();
    b.store(ptr, selected, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);
    let _pre_wgsl = roundtrip_wgsl(&module, &info);

    // Default: all comparisons true => 100u.
    let (res1, info1) = process_overrides(&module, &info, None, &PipelineConstants::default())
        .expect("default process_overrides failed");
    let wgsl1 = roundtrip_wgsl(&res1, &info1);
    assert!(wgsl1.contains("100u"), "{wgsl1}");
    roundtrip_spv(&res1, &info1);

    // Flip spec_flag to false => 200u.
    let mut constants = PipelineConstants::default();
    constants.insert("0".to_string(), 0.0);
    let (res2, info2) = process_overrides(&module, &info, None, &constants)
        .expect("overridden process_overrides failed");
    let wgsl2 = roundtrip_wgsl(&res2, &info2);
    assert!(wgsl2.contains("200u"), "{wgsl2}");
    roundtrip_spv(&res2, &info2);
}

#[test]
fn conversions_sconvert_uconvert_fconvert() {
    let mut b = new_compute_builder_v14();
    b.capability(spirv::Capability::Float64);
    b.capability(spirv::Capability::Int64);

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let i32_ty = b.type_int(32, 1);
    let u32_ty = b.type_int(32, 0);
    let i64_ty = b.type_int(64, 1);
    let u64_ty = b.type_int(64, 0);
    let f32_ty = b.type_float(32, None);
    let f64_ty = b.type_float(64, None);

    let spec_f64 = b.spec_constant_bit64(f64_ty, 3.5f64.to_bits());
    b.decorate(
        spec_f64,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    let spec_u32 = b.spec_constant_bit32(u32_ty, 0xffff_ffff);
    b.decorate(
        spec_u32,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(1)],
    );
    let spec_i32 = b.spec_constant_bit32(i32_ty, (-1i32) as u32);
    b.decorate(
        spec_i32,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(2)],
    );

    // Pure-const opcode-driven signedness conversions:
    // SConvert(u32(0xffffffff)) -> i64(-1) (sign-extended, NOT 0xffffffff)
    // UConvert(i32(-1)) -> u64(0xffffffff) (zero-extended, NOT 0xffffffffffffffff)
    // UConvert(i32(-1)) -> i64(0xffffffff) (zero-extended into signed destination)
    let c_u32_max = b.constant_bit32(u32_ty, 0xffff_ffff);
    let c_i32_neg1 = b.constant_bit32(i32_ty, (-1i32) as u32);
    let c_sconv_i64 = spec_op(
        &mut b,
        i64_ty,
        spirv::Op::SConvert,
        [Operand::IdRef(c_u32_max)],
    );
    let c_uconv_u64 = spec_op(
        &mut b,
        u64_ty,
        spirv::Op::UConvert,
        [Operand::IdRef(c_i32_neg1)],
    );
    let c_uconv_i64 = spec_op(
        &mut b,
        i64_ty,
        spirv::Op::UConvert,
        [Operand::IdRef(c_i32_neg1)],
    );

    // Override-dependent conversions:
    let ov_fconv = spec_op(
        &mut b,
        f32_ty,
        spirv::Op::FConvert,
        [Operand::IdRef(spec_f64)],
    );
    let ov_sconv_i64 = spec_op(
        &mut b,
        i64_ty,
        spirv::Op::SConvert,
        [Operand::IdRef(spec_u32)],
    );
    let ov_uconv_u64 = spec_op(
        &mut b,
        u64_ty,
        spirv::Op::UConvert,
        [Operand::IdRef(spec_i32)],
    );

    let (out_f_var, ptr_f) = add_storage_output_var(&mut b, f32_ty, 0);
    let (out_i64_var, ptr_i64) = add_storage_output_var(&mut b, i64_ty, 1);
    let (out_u64_var, ptr_u64) = add_storage_output_var(&mut b, u64_ty, 2);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let pf = b.access_chain(ptr_f, None, out_f_var, [zero]).unwrap();
    b.store(pf, ov_fconv, None, []).unwrap();

    // c_sconv_i64 (-1) + c_uconv_i64 (0xffffffff) + ov_sconv_i64 (-1) == 0xfffffffd (4294967293li)
    let pi = b.access_chain(ptr_i64, None, out_i64_var, [zero]).unwrap();
    let i_sum1 = b.i_add(i64_ty, None, c_sconv_i64, c_uconv_i64).unwrap();
    let i_sum2 = b.i_add(i64_ty, None, i_sum1, ov_sconv_i64).unwrap();
    b.store(pi, i_sum2, None, []).unwrap();

    // c_uconv_u64 (0xffffffff) + ov_uconv_u64 (0xffffffff) == 0x1fffffffe (8589934590lu)
    let pu = b.access_chain(ptr_u64, None, out_u64_var, [zero]).unwrap();
    let u_sum = b.i_add(u64_ty, None, c_uconv_u64, ov_uconv_u64).unwrap();
    b.store(pu, u_sum, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(
        spirv::ExecutionModel::GLCompute,
        main,
        "main",
        [out_f_var, out_i64_var, out_u64_var],
    );
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);

    // Check pure-const values directly in Naga IR constants.
    let i64_consts: Vec<i64> = module
        .constants
        .iter()
        .filter_map(|(_, c)| match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::I64(v)) => Some(v),
            _ => None,
        })
        .collect();
    assert!(i64_consts.contains(&-1), "{i64_consts:?}");
    assert!(i64_consts.contains(&0xffff_ffff), "{i64_consts:?}");

    let u64_consts: Vec<u64> = module
        .constants
        .iter()
        .filter_map(|(_, c)| match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::U64(v)) => Some(v),
            _ => None,
        })
        .collect();
    assert!(u64_consts.contains(&0xffff_ffff), "{u64_consts:?}");

    let (resolved, resolved_info) =
        process_overrides(&module, &info, None, &PipelineConstants::default())
            .expect("process_overrides failed");
    let wgsl = write_wgsl(&resolved, &resolved_info);
    assert!(wgsl.contains("3.5f"), "{wgsl}");
    assert!(wgsl.contains("4294967293li"), "{wgsl}");
    assert!(wgsl.contains("8589934590lu"), "{wgsl}");
    roundtrip_spv(&resolved, &resolved_info);
}

#[test]
fn composite_extract_insert_and_vector_shuffle() {
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let u32_ty = b.type_int(32, 0);
    let v2u = b.type_vector(u32_ty, 2);
    let v3u = b.type_vector(u32_ty, 3);

    let spec_x = b.spec_constant_bit32(u32_ty, 10);
    b.decorate(
        spec_x,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    let c_u1 = b.constant_bit32(u32_ty, 1);
    let c_u2 = b.constant_bit32(u32_ty, 2);
    let c_u3 = b.constant_bit32(u32_ty, 3);
    let c_u4 = b.constant_bit32(u32_ty, 4);

    // Pure-const composite ops.
    let c_vec1 = b.constant_composite(v2u, [c_u1, c_u2]);
    let c_vec2 = b.constant_composite(v2u, [c_u3, c_u4]);
    let c_shuf_compose = spec_op(
        &mut b,
        v3u,
        spirv::Op::VectorShuffle,
        [
            Operand::IdRef(c_vec1),
            Operand::IdRef(c_vec2),
            Operand::LiteralBit32(1),
            Operand::LiteralBit32(2),
            Operand::LiteralBit32(u32::MAX), // undefined -> 0 (1u)
        ],
    ); // (2, 3, 1)
    let c_inserted = spec_op(
        &mut b,
        v3u,
        spirv::Op::CompositeInsert,
        [
            Operand::IdRef(c_u4),
            Operand::IdRef(c_shuf_compose),
            Operand::LiteralBit32(0),
        ],
    ); // (4, 3, 1)
    let c_extracted = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::CompositeExtract,
        [Operand::IdRef(c_inserted), Operand::LiteralBit32(0)],
    ); // 4u

    // Override-dependent composite ops (non-scalar).
    let ov_vec1 = b.spec_constant_composite(v2u, [spec_x, c_u2]); // (spec_x, 2)
    let ov_swizzle = spec_op(
        &mut b,
        v2u,
        spirv::Op::VectorShuffle,
        [
            Operand::IdRef(ov_vec1),
            Operand::IdRef(c_vec2),
            Operand::LiteralBit32(1),
            Operand::LiteralBit32(0),
        ],
    ); // swizzle path: (2, spec_x)
    let ov_shuf2 = spec_op(
        &mut b,
        v3u,
        spirv::Op::VectorShuffle,
        [
            Operand::IdRef(ov_swizzle),
            Operand::IdRef(c_vec2),
            Operand::LiteralBit32(1),
            Operand::LiteralBit32(2),
            Operand::LiteralBit32(0),
        ],
    ); // compose path: (spec_x, 3, 2)
    let ov_inserted = spec_op(
        &mut b,
        v3u,
        spirv::Op::CompositeInsert,
        [
            Operand::IdRef(c_u4),
            Operand::IdRef(ov_shuf2),
            Operand::LiteralBit32(1),
        ],
    ); // (spec_x, 4, 2)
    let ov_extracted = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::CompositeExtract,
        [Operand::IdRef(ov_inserted), Operand::LiteralBit32(0)],
    ); // spec_x

    let (out_v_var, ptr_v) = add_storage_output_var(&mut b, v3u, 0);
    let (out_u_var, ptr_u) = add_storage_output_var(&mut b, u32_ty, 1);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let pv = b.access_chain(ptr_v, None, out_v_var, [zero]).unwrap();
    b.store(pv, ov_inserted, None, []).unwrap();
    let pu = b.access_chain(ptr_u, None, out_u_var, [zero]).unwrap();
    let total = b.i_add(u32_ty, None, c_extracted, ov_extracted).unwrap();
    b.store(pu, total, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);
    let _pre_wgsl = roundtrip_wgsl(&module, &info);

    let (res1, info1) = process_overrides(&module, &info, None, &PipelineConstants::default())
        .expect("default process_overrides failed");
    let wgsl1 = roundtrip_wgsl(&res1, &info1);
    assert!(wgsl1.contains("vec3<u32>(10u, 4u, 2u)"), "{wgsl1}");
    assert!(wgsl1.contains("14u"), "{wgsl1}");
    roundtrip_spv(&res1, &info1);

    let mut constants = PipelineConstants::default();
    constants.insert("0".to_string(), 25.0);
    let (res2, info2) = process_overrides(&module, &info, None, &constants)
        .expect("overridden process_overrides failed");
    let wgsl2 = roundtrip_wgsl(&res2, &info2);
    assert!(wgsl2.contains("vec3<u32>(25u, 4u, 2u)"), "{wgsl2}");
    assert!(wgsl2.contains("29u"), "{wgsl2}");
    roundtrip_spv(&res2, &info2);
}

#[test]
fn array_length_from_spec_constant_op() {
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let u32_ty = b.type_int(32, 0);

    let c_u2 = b.constant_bit32(u32_ty, 2);
    let c_u3 = b.constant_bit32(u32_ty, 3);
    let const_len = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(c_u2), Operand::IdRef(c_u3)],
    ); // 5u

    let spec_len_base = b.spec_constant_bit32(u32_ty, 4);
    b.decorate(
        spec_len_base,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    let ov_len = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(spec_len_base), Operand::IdRef(c_u2)],
    ); // default: 6u

    let const_arr_ty = b.type_array(u32_ty, const_len);
    let ptr_priv_arr = b.type_pointer(None, spirv::StorageClass::Private, const_arr_ty);
    let priv_arr = b.variable(ptr_priv_arr, None, spirv::StorageClass::Private, None);

    let ov_arr_ty = b.type_array(u32_ty, ov_len);
    let ptr_wg_arr = b.type_pointer(None, spirv::StorageClass::Workgroup, ov_arr_ty);
    let wg_arr = b.variable(ptr_wg_arr, None, spirv::StorageClass::Workgroup, None);

    let ptr_priv_u32 = b.type_pointer(None, spirv::StorageClass::Private, u32_ty);
    let ptr_wg_u32 = b.type_pointer(None, spirv::StorageClass::Workgroup, u32_ty);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let p_priv = b
        .access_chain(ptr_priv_u32, None, priv_arr, [zero])
        .unwrap();
    let v_priv = b.load(u32_ty, None, p_priv, None, []).unwrap();
    let p_wg = b.access_chain(ptr_wg_u32, None, wg_arr, [zero]).unwrap();
    b.store(p_wg, v_priv, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);

    // Pre-override WGSL must emit both element type and count, and round-trip cleanly.
    let pre_wgsl = roundtrip_wgsl(&module, &info);
    assert!(pre_wgsl.contains("array<u32, "), "{pre_wgsl}");
    assert_eq!(pre_wgsl.matches("override ").count(), 1, "{pre_wgsl}");

    let array_sizes = |m: &naga::Module| -> Vec<u32> {
        m.types
            .iter()
            .filter_map(|(_, ty)| match ty.inner {
                naga::TypeInner::Array { size, .. } => match size.resolve(m.to_ctx()).unwrap() {
                    naga::proc::IndexableLength::Known(n) => Some(n),
                    naga::proc::IndexableLength::Dynamic => None,
                },
                _ => None,
            })
            .collect()
    };

    let (res_default, info_default) =
        process_overrides(&module, &info, None, &PipelineConstants::default())
            .expect("default process_overrides failed");
    assert_eq!(array_sizes(&res_default), vec![5, 6]);
    let _wgsl = roundtrip_wgsl(&res_default, &info_default);
    roundtrip_spv(&res_default, &info_default);

    let mut constants = PipelineConstants::default();
    constants.insert("0".to_string(), 10.0);
    let (res_overridden, info_overridden) = process_overrides(&module, &info, None, &constants)
        .expect("overridden process_overrides failed");
    assert_eq!(array_sizes(&res_overridden), vec![5, 12]);
    let _wgsl2 = roundtrip_wgsl(&res_overridden, &info_overridden);
    roundtrip_spv(&res_overridden, &info_overridden);
}

#[test]
fn derived_array_length_preceding_later_override() {
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let u32_ty = b.type_int(32, 0);

    // Override 0 declared before derived array length.
    let spec_a = b.spec_constant_bit32(u32_ty, 4);
    b.decorate(
        spec_a,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    let c_u2 = b.constant_bit32(u32_ty, 2);
    let ov_len = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(spec_a), Operand::IdRef(c_u2)],
    );

    // Creating this array appends an unnamed, ID-less override before spec_b.
    let ov_arr_ty = b.type_array(u32_ty, ov_len);
    let ptr_wg_arr = b.type_pointer(None, spirv::StorageClass::Workgroup, ov_arr_ty);
    let wg_arr = b.variable(ptr_wg_arr, None, spirv::StorageClass::Workgroup, None);

    // Override 1 declared AFTER the derived array length.
    let spec_b = b.spec_constant_bit32(u32_ty, 10);
    b.decorate(
        spec_b,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(1)],
    );
    let c_u3 = b.constant_bit32(u32_ty, 3);
    let ov_val = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::IMul,
        [Operand::IdRef(spec_b), Operand::IdRef(c_u3)],
    );

    let (out_var, ptr_out) = add_storage_output_var(&mut b, u32_ty, 0);
    let ptr_wg_u32 = b.type_pointer(None, spirv::StorageClass::Workgroup, u32_ty);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let p_wg = b.access_chain(ptr_wg_u32, None, wg_arr, [zero]).unwrap();
    b.store(p_wg, ov_val, None, []).unwrap();
    let v_wg = b.load(u32_ty, None, p_wg, None, []).unwrap();
    let p_out = b.access_chain(ptr_out, None, out_var, [zero]).unwrap();
    b.store(p_out, v_wg, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);
    let _pre_wgsl = roundtrip_wgsl(&module, &info);

    let mut constants = PipelineConstants::default();
    constants.insert("0".to_string(), 6.0);
    constants.insert("1".to_string(), 11.0);
    let (resolved, resolved_info) = process_overrides(&module, &info, None, &constants)
        .expect("process_overrides with derived array before later override failed");

    let sizes: Vec<u32> = resolved
        .types
        .iter()
        .filter_map(|(_, ty)| match ty.inner {
            naga::TypeInner::Array { size, .. } => match size.resolve(resolved.to_ctx()).unwrap() {
                naga::proc::IndexableLength::Known(n) => Some(n),
                naga::proc::IndexableLength::Dynamic => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(sizes, vec![8]);

    let wgsl = roundtrip_wgsl(&resolved, &resolved_info);
    assert!(wgsl.contains("33u"), "{wgsl}");
    roundtrip_spv(&resolved, &resolved_info);
}

#[test]
fn local_and_global_variable_initializers() {
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let u32_ty = b.type_int(32, 0);
    let v2u = b.type_vector(u32_ty, 2);

    let spec_k = b.spec_constant_bit32(u32_ty, 3);
    b.decorate(
        spec_k,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    let u1 = b.constant_bit32(u32_ty, 1);
    let u2 = b.constant_bit32(u32_ty, 2);
    let ov_expr = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(spec_k), Operand::IdRef(u1)],
    ); // default: 4u
    let ov_vec = b.spec_constant_composite(v2u, [ov_expr, u2]); // default: (4u, 2u)
    let ov_vec_scaled = spec_op(
        &mut b,
        v2u,
        spirv::Op::IAdd,
        [Operand::IdRef(ov_vec), Operand::IdRef(ov_vec)],
    ); // default: (8u, 4u)

    let ptr_priv = b.type_pointer(None, spirv::StorageClass::Private, u32_ty);
    let priv_var = b.variable(ptr_priv, None, spirv::StorageClass::Private, Some(ov_expr));
    let ptr_priv_v = b.type_pointer(None, spirv::StorageClass::Private, v2u);
    let priv_vec = b.variable(
        ptr_priv_v,
        None,
        spirv::StorageClass::Private,
        Some(ov_vec_scaled),
    );
    let ptr_fn = b.type_pointer(None, spirv::StorageClass::Function, u32_ty);

    let (out_var, ptr_out) = add_storage_output_var(&mut b, u32_ty, 0);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let local_var = b.variable(ptr_fn, None, spirv::StorageClass::Function, Some(ov_expr));
    let v_local = b.load(u32_ty, None, local_var, None, []).unwrap();
    let v_priv = b.load(u32_ty, None, priv_var, None, []).unwrap();
    let v_vec = b.load(v2u, None, priv_vec, None, []).unwrap();
    let v_vec_x = b.composite_extract(u32_ty, None, v_vec, [0]).unwrap();
    let s1 = b.i_add(u32_ty, None, v_local, v_priv).unwrap();
    let s2 = b.i_add(u32_ty, None, s1, v_vec_x).unwrap();
    let s3 = b.i_add(u32_ty, None, s2, ov_expr).unwrap();
    let p_out = b.access_chain(ptr_out, None, out_var, [zero]).unwrap();
    b.store(p_out, s3, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);

    // Pre-override WGSL must emit module-scope expression initializers without panicking.
    let _pre_wgsl = roundtrip_wgsl(&module, &info);

    let (res, res_info) = process_overrides(&module, &info, None, &PipelineConstants::default())
        .expect("default process_overrides failed");
    let wgsl = roundtrip_wgsl(&res, &res_info);
    assert!(wgsl.contains("4u"), "{wgsl}");
    assert!(wgsl.contains("vec2<u32>(8u, 4u)"), "{wgsl}");
    roundtrip_spv(&res, &res_info);

    let mut constants = PipelineConstants::default();
    constants.insert("0".to_string(), 9.0);
    let (res2, res_info2) = process_overrides(&module, &info, None, &constants)
        .expect("overridden process_overrides failed");
    let wgsl2 = roundtrip_wgsl(&res2, &res_info2);
    assert!(wgsl2.contains("10u"), "{wgsl2}");
    assert!(wgsl2.contains("vec2<u32>(20u, 4u)"), "{wgsl2}");
    roundtrip_spv(&res2, &res_info2);
}

#[test]
fn pure_and_override_vector_ops_select_and_logicals() {
    let mut b = new_compute_builder_v14();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let bool_ty = b.type_bool();
    let u32_ty = b.type_int(32, 0);
    let v2u = b.type_vector(u32_ty, 2);
    let v2b = b.type_vector(bool_ty, 2);
    let pair_ty = b.type_struct([u32_ty, v2u]);

    let c_true = b.constant_true(bool_ty);
    let c_false = b.constant_false(bool_ty);
    let c_u1 = b.constant_bit32(u32_ty, 1);
    let c_u2 = b.constant_bit32(u32_ty, 2);
    let c_u3 = b.constant_bit32(u32_ty, 3);
    let c_u4 = b.constant_bit32(u32_ty, 4);
    let c_u10 = b.constant_bit32(u32_ty, 10);
    let c_u20 = b.constant_bit32(u32_ty, 20);

    let spec_flag = b.spec_constant_true(bool_ty);
    b.decorate(
        spec_flag,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );

    // Pure-const vector arithmetic on OpConstantComposite.
    let cv_a = b.constant_composite(v2u, [c_u1, c_u2]);
    let cv_b = b.constant_composite(v2u, [c_u3, c_u4]);
    let cv_sum = spec_op(
        &mut b,
        v2u,
        spirv::Op::IAdd,
        [Operand::IdRef(cv_a), Operand::IdRef(cv_b)],
    ); // (4, 6)

    // Pure-const vector logicals and vector select (both scalar and vector bool condition).
    let cb_tf = b.constant_composite(v2b, [c_true, c_false]);
    let cb_ft = b.constant_composite(v2b, [c_false, c_true]);
    let cb_or = spec_op(
        &mut b,
        v2b,
        spirv::Op::LogicalOr,
        [Operand::IdRef(cb_tf), Operand::IdRef(cb_ft)],
    ); // (true, true)
    let cb_and = spec_op(
        &mut b,
        v2b,
        spirv::Op::LogicalAnd,
        [Operand::IdRef(cb_or), Operand::IdRef(cb_tf)],
    ); // (true, false)
    let cv_sel_vec = spec_op(
        &mut b,
        v2u,
        spirv::Op::Select,
        [
            Operand::IdRef(cb_and),
            Operand::IdRef(cv_sum),
            Operand::IdRef(cv_b),
        ],
    ); // (4, 4)
    let cv_sel_scalar = spec_op(
        &mut b,
        v2u,
        spirv::Op::Select,
        [
            Operand::IdRef(c_false),
            Operand::IdRef(cv_a),
            Operand::IdRef(cv_sel_vec),
        ],
    ); // (4, 4)

    // Pure-const & override SPIR-V 1.4 aggregate OpSelect on struct.
    let c_pair1 = b.constant_composite(pair_ty, [c_u10, cv_a]);
    let c_pair2 = b.constant_composite(pair_ty, [c_u20, cv_b]);
    let c_pair_sel = spec_op(
        &mut b,
        pair_ty,
        spirv::Op::Select,
        [
            Operand::IdRef(c_true),
            Operand::IdRef(c_pair1),
            Operand::IdRef(c_pair2),
        ],
    );
    let c_pair_x = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::CompositeExtract,
        [Operand::IdRef(c_pair_sel), Operand::LiteralBit32(0)],
    ); // 10u

    // Override-dependent vector logicals and aggregate select.
    let ov_vb = b.spec_constant_composite(v2b, [spec_flag, c_false]);
    let ov_vb_and = spec_op(
        &mut b,
        v2b,
        spirv::Op::LogicalAnd,
        [Operand::IdRef(ov_vb), Operand::IdRef(cb_or)],
    );
    let ov_vb_or = spec_op(
        &mut b,
        v2b,
        spirv::Op::LogicalOr,
        [Operand::IdRef(ov_vb_and), Operand::IdRef(cb_ft)],
    ); // default: (true, true); when spec_flag=false: (false, true)
    let ov_vec_sel = spec_op(
        &mut b,
        v2u,
        spirv::Op::Select,
        [
            Operand::IdRef(ov_vb_or),
            Operand::IdRef(cv_sum),
            Operand::IdRef(cv_a),
        ],
    ); // default: (4, 6); when spec_flag=false: (1, 6)
    let ov_pair_sel = spec_op(
        &mut b,
        pair_ty,
        spirv::Op::Select,
        [
            Operand::IdRef(spec_flag),
            Operand::IdRef(c_pair1),
            Operand::IdRef(c_pair2),
        ],
    );
    let ov_pair_x = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::CompositeExtract,
        [Operand::IdRef(ov_pair_sel), Operand::LiteralBit32(0)],
    ); // default: 10u; when spec_flag=false: 20u

    let (out_v_var, ptr_v) = add_storage_output_var(&mut b, v2u, 0);
    let (out_u_var, ptr_u) = add_storage_output_var(&mut b, u32_ty, 1);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let pv = b.access_chain(ptr_v, None, out_v_var, [zero]).unwrap();
    let v_total = b.i_add(v2u, None, cv_sel_scalar, ov_vec_sel).unwrap();
    b.store(pv, v_total, None, []).unwrap();
    let pu = b.access_chain(ptr_u, None, out_u_var, [zero]).unwrap();
    let u_total = b.i_add(u32_ty, None, c_pair_x, ov_pair_x).unwrap();
    b.store(pu, u_total, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(
        spirv::ExecutionModel::GLCompute,
        main,
        "main",
        [out_v_var, out_u_var],
    );
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);
    let _pre_wgsl = roundtrip_wgsl(&module, &info);

    // Default (spec_flag = true): v_total = (4,4) + (4,6) = (8, 10), u_total = 10 + 10 = 20
    let (res1, info1) = process_overrides(&module, &info, None, &PipelineConstants::default())
        .expect("default process_overrides failed");
    let wgsl1 = roundtrip_wgsl(&res1, &info1);
    assert!(wgsl1.contains("vec2<u32>(8u, 10u)"), "{wgsl1}");
    assert!(wgsl1.contains("20u"), "{wgsl1}");
    roundtrip_spv(&res1, &info1);

    // Overridden (spec_flag = false): v_total = (4,4) + (1,6) = (5, 10), u_total = 10 + 20 = 30
    let mut constants = PipelineConstants::default();
    constants.insert("0".to_string(), 0.0);
    let (res2, info2) = process_overrides(&module, &info, None, &constants)
        .expect("overridden process_overrides failed");
    let wgsl2 = roundtrip_wgsl(&res2, &info2);
    assert!(wgsl2.contains("vec2<u32>(5u, 10u)"), "{wgsl2}");
    assert!(wgsl2.contains("30u"), "{wgsl2}");
    roundtrip_spv(&res2, &info2);
}

#[test]
fn exact_integer_smod_precision_and_vectors() {
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let i32_ty = b.type_int(32, 1);
    let u32_ty = b.type_int(32, 0);
    let v2i = b.type_vector(i32_ty, 2);

    let c = |b: &mut Builder, v: i32| b.constant_bit32(i32_ty, v as u32);
    let c7 = c(&mut b, 7);
    let cn7 = c(&mut b, -7);
    let c3 = c(&mut b, 3);
    let cn3 = c(&mut b, -3);
    let c6 = c(&mut b, 6);
    let cn6 = c(&mut b, -6);
    let c2 = c(&mut b, 2);
    let c_big_pos = c(&mut b, 16_777_219); // beyond exact f32 precision!
    let c_big_neg = c(&mut b, -16_777_219);
    let c_max = c(&mut b, i32::MAX);
    let c_max_m1 = c(&mut b, i32::MAX - 1);

    // All 4 sign combinations, exact multiples, precision boundary, and eager-overflow guard.
    let cases = [
        (c7, c3, 1i32),
        (cn7, c3, 2i32),
        (c7, cn3, -2i32),
        (cn7, cn3, -1i32),
        (cn6, c3, 0i32),
        (c6, cn3, 0i32),
        (c_big_pos, c2, 1i32),
        (c_big_neg, c2, 1i32),
        (c_max_m1, c_max, i32::MAX - 1),
    ];
    let mut results = Vec::new();
    for (idx, (x, y, _expected)) in cases.iter().enumerate() {
        let id = spec_op(
            &mut b,
            i32_ty,
            spirv::Op::SMod,
            [Operand::IdRef(*x), Operand::IdRef(*y)],
        );
        b.name(id, format!("smod_{idx}"));
        results.push(id);
    }

    // Vector SMod: (-7, 7) mod (3, -3) == (2, -2)
    let vx = b.constant_composite(v2i, [cn7, c7]);
    let vy = b.constant_composite(v2i, [c3, cn3]);
    let v_smod = spec_op(
        &mut b,
        v2i,
        spirv::Op::SMod,
        [Operand::IdRef(vx), Operand::IdRef(vy)],
    );

    // Override SMod at precision boundary: (-16777219) mod 2 == 1
    let spec_big = b.spec_constant_bit32(i32_ty, (-16_777_219i32) as u32);
    b.decorate(
        spec_big,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    let ov_smod_big = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::SMod,
        [Operand::IdRef(spec_big), Operand::IdRef(c2)],
    );

    let (out_v_var, ptr_v) = add_storage_output_var(&mut b, v2i, 0);
    let (out_i_var, ptr_i) = add_storage_output_var(&mut b, i32_ty, 1);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let pv = b.access_chain(ptr_v, None, out_v_var, [zero]).unwrap();
    b.store(pv, v_smod, None, []).unwrap();
    let pi = b.access_chain(ptr_i, None, out_i_var, [zero]).unwrap();
    let mut acc = ov_smod_big;
    for r in results {
        acc = b.i_add(i32_ty, None, acc, r).unwrap();
    }
    b.store(pi, acc, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);

    // Verify each named pure scalar SMod folded to its exact integer value.
    for (idx, (_, _, expected)) in cases.iter().enumerate() {
        let target_name = format!("smod_{idx}");
        let (_, constant) = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some(target_name.as_str()))
            .unwrap_or_else(|| panic!("missing constant {target_name}"));
        assert_eq!(
            module.global_expressions[constant.init],
            naga::Expression::Literal(naga::Literal::I32(*expected)),
            "wrong folded value for {target_name}"
        );
    }

    let _pre_wgsl = roundtrip_wgsl(&module, &info);
    let (res, res_info) = process_overrides(&module, &info, None, &PipelineConstants::default())
        .expect("default process_overrides failed");
    let wgsl = roundtrip_wgsl(&res, &res_info);
    assert!(wgsl.contains("vec2<i32>(2i, -2i)"), "{wgsl}");
    // Sum of cases (1+2-2-1+0+0+1+1+(MAX-1) = MAX+1 wrapping = MIN) + ov_smod_big(1) = MIN+1
    let expected_sum = cases
        .iter()
        .fold(1i32, |acc, &(_, _, e)| acc.wrapping_add(e));
    assert!(wgsl.contains(&format!("{expected_sum}i")), "{wgsl}");
    roundtrip_spv(&res, &res_info);
}

#[test]
fn shift_signedness_and_fixed_width_left_shift() {
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let i32_ty = b.type_int(32, 1);
    let u32_ty = b.type_int(32, 0);

    let c_u1 = b.constant_bit32(u32_ty, 1);
    let c_in2 = b.constant_bit32(i32_ty, (-2i32) as u32);
    let c_u_msb = b.constant_bit32(u32_ty, 0x8000_0000);

    let spec_in2 = b.spec_constant_bit32(i32_ty, (-2i32) as u32);
    b.decorate(
        spec_in2,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    let spec_u_msb = b.spec_constant_bit32(u32_ty, 0x8000_0000);
    b.decorate(
        spec_u_msb,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(1)],
    );

    // Pure-const:
    // ShiftRightLogical(i32(-2), 1) == 0x7fffffff (logical unsigned shift!)
    let c_srl_i32 = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::ShiftRightLogical,
        [Operand::IdRef(c_in2), Operand::IdRef(c_u1)],
    );
    // ShiftRightArithmetic(u32(0x80000000), 1) == 0xc0000000 (arithmetic signed shift!)
    let c_sra_u32 = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::ShiftRightArithmetic,
        [Operand::IdRef(c_u_msb), Operand::IdRef(c_u1)],
    );
    // ShiftLeftLogical(u32(0x80000000), 1) == 0u (SPIR-V fixed-width bit semantics!)
    let c_shl_wrap = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::ShiftLeftLogical,
        [Operand::IdRef(c_u_msb), Operand::IdRef(c_u1)],
    );

    // Override-dependent equivalents:
    let ov_srl_i32 = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::ShiftRightLogical,
        [Operand::IdRef(spec_in2), Operand::IdRef(c_u1)],
    );
    let ov_sra_u32 = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::ShiftRightArithmetic,
        [Operand::IdRef(spec_u_msb), Operand::IdRef(c_u1)],
    );

    let (out_i_var, ptr_i) = add_storage_output_var(&mut b, i32_ty, 0);
    let (out_u_var, ptr_u) = add_storage_output_var(&mut b, u32_ty, 1);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let pi = b.access_chain(ptr_i, None, out_i_var, [zero]).unwrap();
    let i_xor = b.bitwise_xor(i32_ty, None, c_srl_i32, ov_srl_i32).unwrap();
    b.store(pi, i_xor, None, []).unwrap();

    let pu = b.access_chain(ptr_u, None, out_u_var, [zero]).unwrap();
    let u_sum = b.i_add(u32_ty, None, c_sra_u32, c_shl_wrap).unwrap();
    let u_xor = b.bitwise_xor(u32_ty, None, u_sum, ov_sra_u32).unwrap();
    b.store(pu, u_xor, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);
    let _pre_wgsl = roundtrip_wgsl(&module, &info);

    let i32_consts: Vec<i32> = module
        .constants
        .iter()
        .filter_map(|(_, c)| match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::I32(v)) => Some(v),
            _ => None,
        })
        .collect();
    assert!(i32_consts.contains(&0x7fff_ffff), "{i32_consts:?}");

    let u32_consts: Vec<u32> = module
        .constants
        .iter()
        .filter_map(|(_, c)| match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::U32(v)) => Some(v),
            _ => None,
        })
        .collect();
    assert!(u32_consts.contains(&0xc000_0000), "{u32_consts:?}");
    assert!(u32_consts.contains(&0), "{u32_consts:?}");

    let (res, res_info) = process_overrides(&module, &info, None, &PipelineConstants::default())
        .expect("default process_overrides failed");
    let wgsl = roundtrip_wgsl(&res, &res_info);
    // Both XORs cancel identical pure vs override values to 0.
    assert!(wgsl.contains("0i"), "{wgsl}");
    assert!(wgsl.contains("0u"), "{wgsl}");
    roundtrip_spv(&res, &res_info);
}

#[test]
fn opcode_signedness_div_rem_and_64bit_ops() {
    let mut b = new_compute_builder();
    b.capability(spirv::Capability::Int64);

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let i32_ty = b.type_int(32, 1);
    let u32_ty = b.type_int(32, 0);
    let i64_ty = b.type_int(64, 1);
    let u64_ty = b.type_int(64, 0);

    // Signed division/remainder on unsigned SPIR-V type:
    // SDiv(u32(-6), u32(2)) == u32(-3)
    // SRem(u32(-7), u32(3)) == u32(-1)
    let c_u_neg6 = b.constant_bit32(u32_ty, (-6i32) as u32);
    let c_u_neg7 = b.constant_bit32(u32_ty, (-7i32) as u32);
    let c_u2 = b.constant_bit32(u32_ty, 2);
    let c_u3 = b.constant_bit32(u32_ty, 3);
    let sdiv_on_u32 = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::SDiv,
        [Operand::IdRef(c_u_neg6), Operand::IdRef(c_u2)],
    );
    let srem_on_u32 = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::SRem,
        [Operand::IdRef(c_u_neg7), Operand::IdRef(c_u3)],
    );

    // Unsigned division/modulo on signed SPIR-V type:
    // UDiv(i32(-2), i32(2)) == i32(0x7fffffff)
    // UMod(i32(-1), i32(10)) == i32(5)
    let c_i_neg2 = b.constant_bit32(i32_ty, (-2i32) as u32);
    let c_i_neg1 = b.constant_bit32(i32_ty, (-1i32) as u32);
    let c_i2 = b.constant_bit32(i32_ty, 2);
    let c_i10 = b.constant_bit32(i32_ty, 10);
    let udiv_on_i32 = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::UDiv,
        [Operand::IdRef(c_i_neg2), Operand::IdRef(c_i2)],
    );
    let umod_on_i32 = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::UMod,
        [Operand::IdRef(c_i_neg1), Operand::IdRef(c_i10)],
    );

    // Pure 64-bit integer arithmetic & shifts:
    let c_u64_a = b.constant_bit64(u64_ty, 1u64 << 40);
    let c_u64_b = b.constant_bit64(u64_ty, 5);
    let c_u64_sum = spec_op(
        &mut b,
        u64_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(c_u64_a), Operand::IdRef(c_u64_b)],
    );
    let c_i64_neg = b.constant_bit64(i64_ty, (-16i64) as u64);
    let c_i64_sra = spec_op(
        &mut b,
        i64_ty,
        spirv::Op::ShiftRightArithmetic,
        [Operand::IdRef(c_i64_neg), Operand::IdRef(c_u2)],
    ); // -4i64

    let (out_u_var, ptr_u) = add_storage_output_var(&mut b, u32_ty, 0);
    let (out_i_var, ptr_i) = add_storage_output_var(&mut b, i32_ty, 1);
    let (out_u64_var, ptr_u64) = add_storage_output_var(&mut b, u64_ty, 2);
    let (out_i64_var, ptr_i64) = add_storage_output_var(&mut b, i64_ty, 3);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let pu = b.access_chain(ptr_u, None, out_u_var, [zero]).unwrap();
    let usum = b.i_add(u32_ty, None, sdiv_on_u32, srem_on_u32).unwrap();
    b.store(pu, usum, None, []).unwrap();

    let pi = b.access_chain(ptr_i, None, out_i_var, [zero]).unwrap();
    let isum = b.i_add(i32_ty, None, udiv_on_i32, umod_on_i32).unwrap();
    b.store(pi, isum, None, []).unwrap();

    let pu64 = b.access_chain(ptr_u64, None, out_u64_var, [zero]).unwrap();
    b.store(pu64, c_u64_sum, None, []).unwrap();

    let pi64 = b.access_chain(ptr_i64, None, out_i64_var, [zero]).unwrap();
    b.store(pi64, c_i64_sra, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);

    let u32_consts: Vec<u32> = module
        .constants
        .iter()
        .filter_map(|(_, c)| match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::U32(v)) => Some(v),
            _ => None,
        })
        .collect();
    assert!(u32_consts.contains(&((-3i32) as u32)), "{u32_consts:?}");
    assert!(u32_consts.contains(&((-1i32) as u32)), "{u32_consts:?}");

    let i32_consts: Vec<i32> = module
        .constants
        .iter()
        .filter_map(|(_, c)| match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::I32(v)) => Some(v),
            _ => None,
        })
        .collect();
    assert!(i32_consts.contains(&0x7fff_ffff), "{i32_consts:?}");
    assert!(i32_consts.contains(&5), "{i32_consts:?}");

    let u64_consts: Vec<u64> = module
        .constants
        .iter()
        .filter_map(|(_, c)| match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::U64(v)) => Some(v),
            _ => None,
        })
        .collect();
    assert!(u64_consts.contains(&((1u64 << 40) + 5)), "{u64_consts:?}");

    let i64_consts: Vec<i64> = module
        .constants
        .iter()
        .filter_map(|(_, c)| match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::I64(v)) => Some(v),
            _ => None,
        })
        .collect();
    assert!(i64_consts.contains(&-4), "{i64_consts:?}");

    roundtrip_spv(&module, &info);
}

#[test]
fn pure_const_composite_extract_and_64bit_array_length() {
    let mut b = new_compute_builder();
    b.capability(spirv::Capability::Int64);

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let u32_ty = b.type_int(32, 0);
    let u64_ty = b.type_int(64, 0);
    let v2u = b.type_vector(u32_ty, 2);
    let s_ty = b.type_struct([v2u]);

    let c_u3 = b.constant_bit32(u32_ty, 3);
    let c_u9 = b.constant_bit32(u32_ty, 9);
    let c_vec = b.constant_composite(v2u, [c_u3, c_u9]);
    let c_struct = b.constant_composite(s_ty, [c_vec]);

    // Direct CompositeExtract from OpConstantComposite (tests alias unwrapping).
    let len_direct = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::CompositeExtract,
        [Operand::IdRef(c_vec), Operand::LiteralBit32(0)],
    ); // 3
       // Nested CompositeExtract through struct -> vector.
    let len_nested = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::CompositeExtract,
        [
            Operand::IdRef(c_struct),
            Operand::LiteralBit32(0),
            Operand::LiteralBit32(1),
        ],
    ); // 9
       // 64-bit representable positive length.
    let c_u64_4 = b.constant_bit64(u64_ty, 4);
    let c_u64_3 = b.constant_bit64(u64_ty, 3);
    let len_u64 = spec_op(
        &mut b,
        u64_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(c_u64_4), Operand::IdRef(c_u64_3)],
    ); // 7

    let arr1 = b.type_array(u32_ty, len_direct);
    let arr2 = b.type_array(u32_ty, len_nested);
    let arr3 = b.type_array(u32_ty, len_u64);
    let p1 = b.type_pointer(None, spirv::StorageClass::Private, arr1);
    let p2 = b.type_pointer(None, spirv::StorageClass::Private, arr2);
    let p3 = b.type_pointer(None, spirv::StorageClass::Private, arr3);
    let _v1 = b.variable(p1, None, spirv::StorageClass::Private, None);
    let _v2 = b.variable(p2, None, spirv::StorageClass::Private, None);
    let _v3 = b.variable(p3, None, spirv::StorageClass::Private, None);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);
    let sizes: Vec<u32> = module
        .types
        .iter()
        .filter_map(|(_, ty)| match ty.inner {
            naga::TypeInner::Array { size, .. } => match size.resolve(module.to_ctx()).unwrap() {
                naga::proc::IndexableLength::Known(n) => Some(n),
                naga::proc::IndexableLength::Dynamic => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(sizes, vec![3, 9, 7]);
    let _wgsl = roundtrip_wgsl(&module, &info);
    roundtrip_spv(&module, &info);
}

#[test]
fn pipeline_constants_adjacent_emits_and_side_effects() {
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let u32_ty = b.type_int(32, 0);
    let v2u = b.type_vector(u32_ty, 2);

    let spec_k = b.spec_constant_bit32(u32_ty, 5);
    b.decorate(
        spec_k,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    let c_u1 = b.constant_bit32(u32_ty, 1);
    let c_u2 = b.constant_bit32(u32_ty, 2);

    // Override composite followed by extract (folds to earlier handle during process_overrides).
    let ov_vec = b.spec_constant_composite(v2u, [spec_k, c_u2]);
    let ov_first = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::CompositeExtract,
        [Operand::IdRef(ov_vec), Operand::LiteralBit32(0)],
    );
    let ov_second = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(ov_first), Operand::IdRef(c_u1)],
    );

    let (out_var, ptr_u32) = add_storage_output_var(&mut b, u32_ty, 0);
    let zero = b.constant_bit32(u32_ty, 0);

    // Helper function taking a value and storing it (side-effecting Call statement).
    let helper_fn_ty = b.type_function(void, [u32_ty]);
    let helper = b
        .begin_function(void, None, spirv::FunctionControl::NONE, helper_fn_ty)
        .unwrap();
    let param = b.function_parameter(u32_ty).unwrap();
    b.begin_block(None).unwrap();
    let hp = b.access_chain(ptr_u32, None, out_var, [zero]).unwrap();
    b.store(hp, param, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    // Side-effecting Store followed by another expression + Call using folded override operands.
    let p0 = b.access_chain(ptr_u32, None, out_var, [zero]).unwrap();
    b.store(p0, ov_first, None, []).unwrap();
    let loaded = b.load(u32_ty, None, p0, None, []).unwrap();
    let combined = b.i_add(u32_ty, None, loaded, ov_second).unwrap();
    b.function_call(void, None, helper, [combined]).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);
    let _pre_wgsl = roundtrip_wgsl(&module, &info);

    let mut constants = PipelineConstants::default();
    constants.insert("0".to_string(), 12.0);
    let (res, res_info) = process_overrides(&module, &info, None, &constants)
        .expect("process_overrides with adjacent emits and side effects failed");
    let wgsl = roundtrip_wgsl(&res, &res_info);
    assert!(wgsl.contains("12u"), "{wgsl}");
    assert!(wgsl.contains("13u"), "{wgsl}");
    roundtrip_spv(&res, &res_info);
}

#[test]
fn unsupported_and_invalid_spec_constant_op() {
    // OpQuantizeToF16 is not implemented in spv-in.
    {
        let mut b = new_compute_builder();
        let f32_ty = b.type_float(32, None);
        let c_f1 = b.constant_bit32(f32_ty, 1.0f32.to_bits());
        let _ = spec_op(
            &mut b,
            f32_ty,
            spirv::Op::QuantizeToF16,
            [Operand::IdRef(c_f1)],
        );
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(
                err,
                spv::Error::UnsupportedInstruction(
                    spv::ModuleState::Type,
                    spirv::Op::QuantizeToF16
                )
            ),
            "unexpected error: {err:?}"
        );
    }

    // Kernel-only OpBitcast is not allowed in Shader OpSpecConstantOp.
    {
        let mut b = new_compute_builder();
        let u32_ty = b.type_int(32, 0);
        let f32_ty = b.type_float(32, None);
        let c_bits = b.constant_bit32(u32_ty, 0x3f80_0000);
        let _ = spec_op(&mut b, f32_ty, spirv::Op::Bitcast, [Operand::IdRef(c_bits)]);
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(
                err,
                spv::Error::UnsupportedInstruction(spv::ModuleState::Type, spirv::Op::Bitcast)
            ),
            "unexpected error: {err:?}"
        );
    }

    // Function-only opcode OpFAdd is not allowed in Shader OpSpecConstantOp.
    {
        let mut b = new_compute_builder();
        let f32_ty = b.type_float(32, None);
        let c_f1 = b.constant_bit32(f32_ty, 1.0f32.to_bits());
        let _ = spec_op(
            &mut b,
            f32_ty,
            spirv::Op::FAdd,
            [Operand::IdRef(c_f1), Operand::IdRef(c_f1)],
        );
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(
                err,
                spv::Error::UnsupportedInstruction(spv::ModuleState::Type, spirv::Op::FAdd)
            ),
            "unexpected error: {err:?}"
        );
    }

    // Wrong operand count for OpIAdd inside OpSpecConstantOp.
    {
        let mut b = new_compute_builder();
        let u32_ty = b.type_int(32, 0);
        let c_u1 = b.constant_bit32(u32_ty, 1);
        let _ = spec_op(&mut b, u32_ty, spirv::Op::IAdd, [Operand::IdRef(c_u1)]);
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(
                err,
                spv::Error::InvalidOperandCount(spirv::Op::SpecConstantOp, 5)
            ),
            "unexpected error: {err:?}"
        );
    }

    // Empty index list for CompositeExtract.
    {
        let mut b = new_compute_builder();
        let u32_ty = b.type_int(32, 0);
        let v2u = b.type_vector(u32_ty, 2);
        let c_u1 = b.constant_bit32(u32_ty, 1);
        let c_vec = b.constant_composite(v2u, [c_u1, c_u1]);
        let _ = spec_op(
            &mut b,
            v2u,
            spirv::Op::CompositeExtract,
            [Operand::IdRef(c_vec)],
        );
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(
                err,
                spv::Error::InvalidOperandCount(spirv::Op::SpecConstantOp, 5)
            ),
            "unexpected error: {err:?}"
        );
    }

    // Empty index list for CompositeInsert.
    {
        let mut b = new_compute_builder();
        let u32_ty = b.type_int(32, 0);
        let v2u = b.type_vector(u32_ty, 2);
        let c_u1 = b.constant_bit32(u32_ty, 1);
        let c_vec = b.constant_composite(v2u, [c_u1, c_u1]);
        let _ = spec_op(
            &mut b,
            v2u,
            spirv::Op::CompositeInsert,
            [Operand::IdRef(c_u1), Operand::IdRef(c_vec)],
        );
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(
                err,
                spv::Error::InvalidOperandCount(spirv::Op::SpecConstantOp, 6)
            ),
            "unexpected error: {err:?}"
        );
    }

    // VectorShuffle selector count mismatch.
    {
        let mut b = new_compute_builder();
        let u32_ty = b.type_int(32, 0);
        let v2u = b.type_vector(u32_ty, 2);
        let v3u = b.type_vector(u32_ty, 3);
        let c_u1 = b.constant_bit32(u32_ty, 1);
        let c_vec = b.constant_composite(v2u, [c_u1, c_u1]);
        let _ = spec_op(
            &mut b,
            v3u,
            spirv::Op::VectorShuffle,
            [
                Operand::IdRef(c_vec),
                Operand::IdRef(c_vec),
                Operand::LiteralBit32(0),
                Operand::LiteralBit32(1),
            ],
        );
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(
                err,
                spv::Error::InvalidOperandCount(spirv::Op::SpecConstantOp, 8)
            ),
            "unexpected error: {err:?}"
        );
    }

    // Unknown nested opcode word must preserve full 32-bit word without truncation.
    {
        let inst = |op: spirv::Op, wc: u32| (wc << 16) | (op as u32);
        let words: &[u32] = &[
            spirv::MAGIC_NUMBER,
            0x0001_0300,
            0,
            5,
            0,
            inst(spirv::Op::Capability, 2),
            spirv::Capability::Shader as u32,
            inst(spirv::Op::MemoryModel, 3),
            spirv::AddressingModel::Logical as u32,
            spirv::MemoryModel::GLSL450 as u32,
            inst(spirv::Op::TypeInt, 4),
            1,
            32,
            0,
            inst(spirv::Op::SpecConstantOp, 4),
            1,
            2,
            0x1234_5678,
        ];
        let bytes = words_to_bytes(words);
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(err, spv::Error::UnknownSpecConstantOp(0x1234_5678)),
            "unexpected error: {err:?}"
        );
    }

    // Negative i32 array length must be rejected.
    {
        let mut b = new_compute_builder();
        let i32_ty = b.type_int(32, 1);
        let u32_ty = b.type_int(32, 0);
        let c_neg5 = b.constant_bit32(i32_ty, (-5i32) as u32);
        let _ = b.type_array(u32_ty, c_neg5);
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(err, spv::Error::InvalidArraySize(_)),
            "unexpected error: {err:?}"
        );
    }

    // Vector override expression must be rejected as an array length.
    {
        let mut b = new_compute_builder();
        let u32_ty = b.type_int(32, 0);
        let v2u = b.type_vector(u32_ty, 2);
        let spec_k = b.spec_constant_bit32(u32_ty, 2);
        b.decorate(
            spec_k,
            spirv::Decoration::SpecId,
            [Operand::LiteralBit32(0)],
        );
        let ov_vec = b.spec_constant_composite(v2u, [spec_k, spec_k]);
        let _ = b.type_array(u32_ty, ov_vec);
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(err, spv::Error::InvalidArraySize(_)),
            "unexpected error: {err:?}"
        );
    }
}

#[test]
fn spec_constant_op_in_control_flow_phi_and_multi_entry_point() {
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let bool_ty = b.type_bool();
    let u32_ty = b.type_int(32, 0);

    let spec_k = b.spec_constant_bit32(u32_ty, 5);
    b.decorate(
        spec_k,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    let spec_cond = b.spec_constant_true(bool_ty);
    b.decorate(
        spec_cond,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(1)],
    );

    let u1 = b.constant_bit32(u32_ty, 1);
    let u2 = b.constant_bit32(u32_ty, 2);
    let ov_a = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(spec_k), Operand::IdRef(u1)],
    ); // default: 6
    let ov_b = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::IMul,
        [Operand::IdRef(spec_k), Operand::IdRef(u2)],
    ); // default: 10

    let (out_var, ptr_u32) = add_storage_output_var(&mut b, u32_ty, 0);
    let zero = b.constant_bit32(u32_ty, 0);

    // Entry point 1: uses ov_a and ov_b inside branches and OpPhi.
    let ep1 = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    let _entry = b.begin_block(None).unwrap();
    let then_lbl = b.id();
    let else_lbl = b.id();
    let merge_lbl = b.id();
    b.selection_merge(merge_lbl, spirv::SelectionControl::NONE)
        .unwrap();
    b.branch_conditional(spec_cond, then_lbl, else_lbl, [])
        .unwrap();

    b.begin_block(Some(then_lbl)).unwrap();
    b.branch(merge_lbl).unwrap();

    b.begin_block(Some(else_lbl)).unwrap();
    b.branch(merge_lbl).unwrap();

    b.begin_block(Some(merge_lbl)).unwrap();
    let phi = b
        .phi(u32_ty, None, [(ov_a, then_lbl), (ov_b, else_lbl)])
        .unwrap();
    let ptr = b.access_chain(ptr_u32, None, out_var, [zero]).unwrap();
    b.store(ptr, phi, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    // Entry point 2: does not reference any SpecConstantOp.
    let ep2 = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let ptr2 = b.access_chain(ptr_u32, None, out_var, [zero]).unwrap();
    b.store(ptr2, u1, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, ep1, "ep_uses_spec", []);
    b.execution_mode(ep1, spirv::ExecutionMode::LocalSize, [1, 1, 1]);
    b.entry_point(spirv::ExecutionModel::GLCompute, ep2, "ep_plain", []);
    b.execution_mode(ep2, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);
    let _pre_wgsl = roundtrip_wgsl(&module, &info);

    // Lazy materialization must not clone unused override-expression DAGs into ep_plain.
    let ep_plain = module
        .entry_points
        .iter()
        .find(|ep| ep.name == "ep_plain")
        .unwrap();
    assert!(
        !ep_plain
            .function
            .expressions
            .iter()
            .any(|(_, e)| matches!(*e, naga::Expression::Binary { .. })),
        "unused override expressions should not be materialized into ep_plain"
    );

    // Override spec_cond = false, spec_k = 7 => else branch => 14u.
    let mut constants = PipelineConstants::default();
    constants.insert("0".to_string(), 7.0);
    constants.insert("1".to_string(), 0.0);
    let (res1, info1) = process_overrides(
        &module,
        &info,
        Some((naga::ShaderStage::Compute, "ep_uses_spec")),
        &constants,
    )
    .expect("ep_uses_spec process_overrides failed");
    let wgsl1 = roundtrip_wgsl(&res1, &info1);
    assert!(wgsl1.contains("14u"), "{wgsl1}");
    roundtrip_spv(&res1, &info1);

    // ep_plain compacts away all unused spec constants/overrides.
    let (res2, info2) = process_overrides(
        &module,
        &info,
        Some((naga::ShaderStage::Compute, "ep_plain")),
        &PipelineConstants::default(),
    )
    .expect("ep_plain process_overrides failed");
    assert!(res2.overrides.is_empty());
    let _wgsl2 = roundtrip_wgsl(&res2, &info2);
    roundtrip_spv(&res2, &info2);
}

#[test]
fn body_smod_scalar_and_vector_and_smod_errors() {
    // Ordinary function-body scalar and vector OpSMod must validate before specialization.
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let i32_ty = b.type_int(32, 1);
    let u32_ty = b.type_int(32, 0);
    let v2i = b.type_vector(i32_ty, 2);

    let (in_i_var, ptr_in_i) = add_storage_output_var(&mut b, i32_ty, 0);
    let (in_v_var, ptr_in_v) = add_storage_output_var(&mut b, v2i, 1);
    let zero = b.constant_bit32(u32_ty, 0);
    let c3 = b.constant_bit32(i32_ty, 3);
    let cn3 = b.constant_bit32(i32_ty, (-3i32) as u32);
    let cv_div = b.constant_composite(v2i, [c3, cn3]);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let pi = b.access_chain(ptr_in_i, None, in_i_var, [zero]).unwrap();
    let x = b.load(i32_ty, None, pi, None, []).unwrap();
    let s_mod = b.s_mod(i32_ty, None, x, c3).unwrap();
    b.store(pi, s_mod, None, []).unwrap();

    let pv = b.access_chain(ptr_in_v, None, in_v_var, [zero]).unwrap();
    let vx = b.load(v2i, None, pv, None, []).unwrap();
    let v_mod = b.s_mod(v2i, None, vx, cv_div).unwrap();
    b.store(pv, v_mod, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);
    let _wgsl = roundtrip_wgsl(&module, &info);
    roundtrip_spv(&module, &info);

    // Pure SMod MIN % -1 returns a typed overflow error.
    {
        let mut b = new_compute_builder();
        let i32_ty = b.type_int(32, 1);
        let c_min = b.constant_bit32(i32_ty, i32::MIN as u32);
        let c_neg1 = b.constant_bit32(i32_ty, (-1i32) as u32);
        let _ = spec_op(
            &mut b,
            i32_ty,
            spirv::Op::SMod,
            [Operand::IdRef(c_min), Operand::IdRef(c_neg1)],
        );
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(
                err,
                spv::Error::ConstantEvaluatorError(naga::proc::ConstantEvaluatorError::Overflow(_))
            ),
            "unexpected error: {err:?}"
        );
    }

    // Pure SMod by zero returns a typed remainder-by-zero error.
    {
        let mut b = new_compute_builder();
        let i32_ty = b.type_int(32, 1);
        let c_7 = b.constant_bit32(i32_ty, 7);
        let c_0 = b.constant_bit32(i32_ty, 0);
        let _ = spec_op(
            &mut b,
            i32_ty,
            spirv::Op::SMod,
            [Operand::IdRef(c_7), Operand::IdRef(c_0)],
        );
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(
                err,
                spv::Error::ConstantEvaluatorError(
                    naga::proc::ConstantEvaluatorError::RemainderByZero
                )
            ),
            "unexpected error: {err:?}"
        );
    }
}

#[test]
fn override_wrapping_left_shift_global_and_function() {
    let mut b = new_compute_builder();

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let u32_ty = b.type_int(32, 0);
    let i32_ty = b.type_int(32, 1);

    // SpecId 0: shift amount for u32 0x80000000 << k (default k = 1 -> wraps to 0u)
    let spec_shift = b.spec_constant_bit32(u32_ty, 1);
    b.decorate(
        spec_shift,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    // SpecId 1: shift amount for signed 1i32 << k (default k = 31 -> wraps to i32::MIN)
    let spec_signed_shift = b.spec_constant_bit32(u32_ty, 31);
    b.decorate(
        spec_signed_shift,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(1)],
    );

    let c_msb = b.constant_bit32(u32_ty, 0x8000_0000);
    let c_u4 = b.constant_bit32(u32_ty, 4);
    let c_i1 = b.constant_bit32(i32_ty, 1);

    // Used in both global initializer and derived array length: (0x80000000u << k) + 4u.
    let ov_wrap_u = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::ShiftLeftLogical,
        [Operand::IdRef(c_msb), Operand::IdRef(spec_shift)],
    );
    let ov_arr_len = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::IAdd,
        [Operand::IdRef(ov_wrap_u), Operand::IdRef(c_u4)],
    );
    // Function-only signed wrapping left shift: 1i32 << 31u == i32::MIN.
    let ov_wrap_i = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::ShiftLeftLogical,
        [Operand::IdRef(c_i1), Operand::IdRef(spec_signed_shift)],
    );

    let arr_ty = b.type_array(u32_ty, ov_arr_len);
    let ptr_wg_arr = b.type_pointer(None, spirv::StorageClass::Workgroup, arr_ty);
    let wg_arr = b.variable(ptr_wg_arr, None, spirv::StorageClass::Workgroup, None);
    let ptr_wg_u32 = b.type_pointer(None, spirv::StorageClass::Workgroup, u32_ty);

    let ptr_priv_u32 = b.type_pointer(None, spirv::StorageClass::Private, u32_ty);
    let priv_u = b.variable(
        ptr_priv_u32,
        None,
        spirv::StorageClass::Private,
        Some(ov_wrap_u),
    );

    let (out_u_var, ptr_out_u) = add_storage_output_var(&mut b, u32_ty, 0);
    let (out_i_var, ptr_out_i) = add_storage_output_var(&mut b, i32_ty, 1);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let p_wg = b.access_chain(ptr_wg_u32, None, wg_arr, [zero]).unwrap();
    let v_priv = b.load(u32_ty, None, priv_u, None, []).unwrap();
    b.store(p_wg, v_priv, None, []).unwrap();
    let p_out_u = b.access_chain(ptr_out_u, None, out_u_var, [zero]).unwrap();
    b.store(p_out_u, ov_wrap_u, None, []).unwrap();
    let p_out_i = b.access_chain(ptr_out_i, None, out_i_var, [zero]).unwrap();
    b.store(p_out_i, ov_wrap_i, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);
    let _pre_wgsl = roundtrip_wgsl(&module, &info);

    // Default: k=1 -> 0x80000000u << 1 == 0u, array length == 4, 1i32 << 31 == i32::MIN.
    let (res_def, info_def) =
        process_overrides(&module, &info, None, &PipelineConstants::default())
            .expect("default process_overrides failed on wrapping left shift");
    let wgsl_def = roundtrip_wgsl(&res_def, &info_def);
    assert!(wgsl_def.contains("array<u32, 4u>"), "{wgsl_def}");
    assert!(wgsl_def.contains("global_1: u32 = 0u;"), "{wgsl_def}");
    assert!(wgsl_def.contains("global_2.member = 0u;"), "{wgsl_def}");
    assert!(wgsl_def.contains("i32(-2147483648)"), "{wgsl_def}");
    roundtrip_spv(&res_def, &info_def);

    // Supplied overrides: k=2 -> 0x80000000u << 2 == 0u, signed_shift=30 -> 1i32 << 30 == 1073741824i.
    let mut constants = PipelineConstants::default();
    constants.insert("0".to_string(), 2.0);
    constants.insert("1".to_string(), 30.0);
    let (res_ov, info_ov) = process_overrides(&module, &info, None, &constants)
        .expect("supplied process_overrides failed on wrapping left shift");
    let wgsl_ov = roundtrip_wgsl(&res_ov, &info_ov);
    assert!(wgsl_ov.contains("array<u32, 4u>"), "{wgsl_ov}");
    assert!(wgsl_ov.contains("1073741824i"), "{wgsl_ov}");
    roundtrip_spv(&res_ov, &info_ov);
}

#[test]
fn mixed_width_64bit_shift_counts_and_unsigned_snegate() {
    let mut b = new_compute_builder();
    b.capability(spirv::Capability::Int64);

    let void = b.type_void();
    let fn_ty = b.type_function(void, []);
    let u32_ty = b.type_int(32, 0);
    let i32_ty = b.type_int(32, 1);
    let u64_ty = b.type_int(64, 0);
    let v2u32 = b.type_vector(u32_ty, 2);
    let v2u64 = b.type_vector(u64_ty, 2);

    let c_u32_1 = b.constant_bit32(u32_ty, 1);
    let c_u32_2 = b.constant_bit32(u32_ty, 2);
    let c_u32_3 = b.constant_bit32(u32_ty, 3);
    let c_u32_msb = b.constant_bit32(u32_ty, 0x8000_0000);
    let c_i32_neg2 = b.constant_bit32(i32_ty, (-2i32) as u32);
    let c_u64_1 = b.constant_bit64(u64_ty, 1);
    let c_u64_2 = b.constant_bit64(u64_ty, 2);

    // Pure mixed-width scalar shifts with 64-bit shift count:
    let shl_u32_u64 = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::ShiftLeftLogical,
        [Operand::IdRef(c_u32_1), Operand::IdRef(c_u64_1)],
    );
    b.name(shl_u32_u64, "shl_u32_u64"); // 2u32
    let shl_wrap_u32_u64 = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::ShiftLeftLogical,
        [Operand::IdRef(c_u32_msb), Operand::IdRef(c_u64_1)],
    );
    b.name(shl_wrap_u32_u64, "shl_wrap_u32_u64"); // 0u32
    let srl_i32_u64 = spec_op(
        &mut b,
        i32_ty,
        spirv::Op::ShiftRightLogical,
        [Operand::IdRef(c_i32_neg2), Operand::IdRef(c_u64_1)],
    );
    b.name(srl_i32_u64, "srl_i32_u64"); // 0x7fff_ffffi32

    // Pure mixed-width vector shift: vec2<u32>(1, 3) << vec2<u64>(1, 2) == vec2<u32>(2, 12).
    let cv_base = b.constant_composite(v2u32, [c_u32_1, c_u32_3]);
    let cv_shift = b.constant_composite(v2u64, [c_u64_1, c_u64_2]);
    let v_shl = spec_op(
        &mut b,
        v2u32,
        spirv::Op::ShiftLeftLogical,
        [Operand::IdRef(cv_base), Operand::IdRef(cv_shift)],
    );

    // Pure and override unsigned-declared OpSNegate (scalar and vector).
    let pure_uneg = spec_op(
        &mut b,
        u32_ty,
        spirv::Op::SNegate,
        [Operand::IdRef(c_u32_1)],
    );
    b.name(pure_uneg, "pure_uneg"); // 0xffff_ffffu32
    let cv_12 = b.constant_composite(v2u32, [c_u32_1, c_u32_2]);
    let pure_v_uneg = spec_op(&mut b, v2u32, spirv::Op::SNegate, [Operand::IdRef(cv_12)]);

    let spec_u = b.spec_constant_bit32(u32_ty, 1);
    b.decorate(
        spec_u,
        spirv::Decoration::SpecId,
        [Operand::LiteralBit32(0)],
    );
    let ov_uneg = spec_op(&mut b, u32_ty, spirv::Op::SNegate, [Operand::IdRef(spec_u)]);

    let (out_u_var, ptr_u) = add_storage_output_var(&mut b, u32_ty, 0);
    let (out_v_var, ptr_v) = add_storage_output_var(&mut b, v2u32, 1);
    let zero = b.constant_bit32(u32_ty, 0);

    let main = b
        .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let pu = b.access_chain(ptr_u, None, out_u_var, [zero]).unwrap();
    // Also exercise ordinary function-body unsigned OpSNegate!
    let body_uneg = b.s_negate(u32_ty, None, ov_uneg).unwrap(); // -(-1) == 1u
    let u_sum = b.i_add(u32_ty, None, body_uneg, shl_u32_u64).unwrap(); // 3u
    b.store(pu, u_sum, None, []).unwrap();

    let pv = b.access_chain(ptr_v, None, out_v_var, [zero]).unwrap();
    let v_sum = b.i_add(v2u32, None, v_shl, pure_v_uneg).unwrap(); // (2, 12) + (-1, -2) == (1, 10)
    b.store(pv, v_sum, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
    b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    let (module, info) = parse_and_validate(b);

    let find_const = |name: &str| {
        let (_, c) = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("missing constant {name}"));
        module.global_expressions[c.init].clone()
    };
    assert_eq!(
        find_const("shl_u32_u64"),
        naga::Expression::Literal(naga::Literal::U32(2))
    );
    assert_eq!(
        find_const("shl_wrap_u32_u64"),
        naga::Expression::Literal(naga::Literal::U32(0))
    );
    assert_eq!(
        find_const("srl_i32_u64"),
        naga::Expression::Literal(naga::Literal::I32(0x7fff_ffff))
    );
    assert_eq!(
        find_const("pure_uneg"),
        naga::Expression::Literal(naga::Literal::U32(0xffff_ffff))
    );

    let (res, res_info) = process_overrides(&module, &info, None, &PipelineConstants::default())
        .expect("default process_overrides failed");
    let wgsl = roundtrip_wgsl(&res, &res_info);
    assert!(wgsl.contains("3u"), "{wgsl}");
    assert!(wgsl.contains("vec2<u32>(1u, 10u)"), "{wgsl}");
    roundtrip_spv(&res, &res_info);

    // Out-of-range 64-bit shift count (1u64 << 32) must not truncate to 0!
    {
        let mut b = new_compute_builder();
        b.capability(spirv::Capability::Int64);
        let u32_ty = b.type_int(32, 0);
        let u64_ty = b.type_int(64, 0);
        let c_u32_1 = b.constant_bit32(u32_ty, 1);
        let c_u64_oob = b.constant_bit64(u64_ty, 1u64 << 32);
        let _ = spec_op(
            &mut b,
            u32_ty,
            spirv::Op::ShiftLeftLogical,
            [Operand::IdRef(c_u32_1), Operand::IdRef(c_u64_oob)],
        );
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(
                err,
                spv::Error::ConstantEvaluatorError(
                    naga::proc::ConstantEvaluatorError::ShiftedMoreThan32Bits
                )
            ),
            "unexpected error: {err:?}"
        );
    }
}

#[test]
fn derived_64bit_array_length_and_oob_extract_rejected() {
    // Override-dependent 64-bit array length (i32 widened to i64) must fail cleanly at import.
    {
        let mut b = new_compute_builder();
        b.capability(spirv::Capability::Int64);
        let i32_ty = b.type_int(32, 1);
        let i64_ty = b.type_int(64, 1);
        let u32_ty = b.type_int(32, 0);
        let spec_len = b.spec_constant_bit32(i32_ty, 4);
        b.decorate(
            spec_len,
            spirv::Decoration::SpecId,
            [Operand::LiteralBit32(0)],
        );
        let len_i64 = spec_op(
            &mut b,
            i64_ty,
            spirv::Op::SConvert,
            [Operand::IdRef(spec_len)],
        );
        let _ = b.type_array(u32_ty, len_i64);
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(err, spv::Error::InvalidArraySize(_)),
            "unexpected error: {err:?}"
        );
    }

    // Out-of-bounds override-dependent fixed-array CompositeExtract must fail at import.
    {
        let mut b = new_compute_builder();
        let u32_ty = b.type_int(32, 0);
        let c_len = b.constant_bit32(u32_ty, 2);
        let arr_ty = b.type_array(u32_ty, c_len);
        let spec_k = b.spec_constant_bit32(u32_ty, 5);
        b.decorate(
            spec_k,
            spirv::Decoration::SpecId,
            [Operand::LiteralBit32(0)],
        );
        let ov_arr = b.spec_constant_composite(arr_ty, [spec_k, spec_k]);
        let _ = spec_op(
            &mut b,
            u32_ty,
            spirv::Op::CompositeExtract,
            [Operand::IdRef(ov_arr), Operand::LiteralBit32(2)],
        );
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(err, spv::Error::InvalidAccessIndex(2)),
            "unexpected error: {err:?}"
        );
    }
}

#[test]
fn wgsl_global_expression_dag_budget_and_anonymous_override_without_init() {
    // A deep shared DAG (x_{i+1} = x_i + x_i, 15 levels -> 2^15 = 32768 expanded nodes)
    // must hit the WGSL expansion budget cleanly with a typed error.
    {
        let mut b = new_compute_builder();
        let void = b.type_void();
        let fn_ty = b.type_function(void, []);
        let u32_ty = b.type_int(32, 0);
        let mut cur = b.spec_constant_bit32(u32_ty, 1);
        b.decorate(cur, spirv::Decoration::SpecId, [Operand::LiteralBit32(0)]);
        for _ in 0..15 {
            cur = spec_op(
                &mut b,
                u32_ty,
                spirv::Op::IAdd,
                [Operand::IdRef(cur), Operand::IdRef(cur)],
            );
        }
        let ptr_priv = b.type_pointer(None, spirv::StorageClass::Private, u32_ty);
        let _priv_var = b.variable(ptr_priv, None, spirv::StorageClass::Private, Some(cur));
        let main = b
            .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
            .unwrap();
        b.begin_block(None).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
        b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

        let (module, info) = parse_and_validate(b);
        let err =
            naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
                .unwrap_err();
        assert!(
            matches!(err, naga::back::wgsl::Error::Unimplemented(_)),
            "expected Unimplemented budget error, got: {err:?}"
        );
    }

    // Validated IR with an initializer-free anonymous override must retain its declaration.
    {
        let mut module = naga::Module::default();
        let u32_ty = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Scalar(naga::Scalar::U32),
            },
            Default::default(),
        );
        let ov = module.overrides.append(
            naga::Override {
                name: None,
                id: None,
                ty: u32_ty,
                init: None,
            },
            Default::default(),
        );
        let ov_expr = module
            .global_expressions
            .append(naga::Expression::Override(ov), Default::default());
        module.global_variables.append(
            naga::GlobalVariable {
                name: Some("g".into()),
                space: naga::AddressSpace::Private,
                binding: None,
                ty: u32_ty,
                init: Some(ov_expr),
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            Default::default(),
        );
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .expect("module with anonymous init-less override should validate");
        let wgsl = roundtrip_wgsl(&module, &info);
        assert!(wgsl.contains("override "), "{wgsl}");
    }

    // A large ordinary linear aggregate (array<array<u32, 64>, 64> with 4,161 distinct nodes)
    // must still succeed in WGSL output.
    {
        let mut module = naga::Module::default();
        let u32_ty = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Scalar(naga::Scalar::U32),
            },
            Default::default(),
        );
        let inner_arr_ty = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Array {
                    base: u32_ty,
                    size: naga::ArraySize::Constant(core::num::NonZeroU32::new(64).unwrap()),
                    stride: 4,
                },
            },
            Default::default(),
        );
        let outer_arr_ty = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Array {
                    base: inner_arr_ty,
                    size: naga::ArraySize::Constant(core::num::NonZeroU32::new(64).unwrap()),
                    stride: 256,
                },
            },
            Default::default(),
        );
        let mut rows = Vec::with_capacity(64);
        for row in 0..64u32 {
            let mut cols = Vec::with_capacity(64);
            for col in 0..64u32 {
                cols.push(module.global_expressions.append(
                    naga::Expression::Literal(naga::Literal::U32(row * 64 + col)),
                    Default::default(),
                ));
            }
            rows.push(module.global_expressions.append(
                naga::Expression::Compose {
                    ty: inner_arr_ty,
                    components: cols,
                },
                Default::default(),
            ));
        }
        let table_init = module.global_expressions.append(
            naga::Expression::Compose {
                ty: outer_arr_ty,
                components: rows,
            },
            Default::default(),
        );
        module.constants.append(
            naga::Constant {
                name: Some("BIG_TABLE".into()),
                ty: outer_arr_ty,
                init: table_init,
            },
            Default::default(),
        );
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .expect("large linear aggregate should validate");
        let wgsl = roundtrip_wgsl(&module, &info);
        assert!(wgsl.contains("const BIG_TABLE:"), "{wgsl}");
    }

    // Chained anonymous overrides expanding exponentially must hit the WGSL budget cleanly.
    {
        let mut module = naga::Module::default();
        let u32_ty = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Scalar(naga::Scalar::U32),
            },
            Default::default(),
        );
        let lit_1 = module.global_expressions.append(
            naga::Expression::Literal(naga::Literal::U32(1)),
            Default::default(),
        );
        let mut prev_ov = module.overrides.append(
            naga::Override {
                name: Some("base_ov".into()),
                id: Some(0),
                ty: u32_ty,
                init: Some(lit_1),
            },
            Default::default(),
        );
        for _ in 0..15 {
            let lhs = module
                .global_expressions
                .append(naga::Expression::Override(prev_ov), Default::default());
            let rhs = module
                .global_expressions
                .append(naga::Expression::Override(prev_ov), Default::default());
            let sum = module.global_expressions.append(
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: lhs,
                    right: rhs,
                },
                Default::default(),
            );
            prev_ov = module.overrides.append(
                naga::Override {
                    name: None,
                    id: None,
                    ty: u32_ty,
                    init: Some(sum),
                },
                Default::default(),
            );
        }
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .expect("chained anonymous overrides should validate");
        let err =
            naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
                .unwrap_err();
        assert!(
            matches!(err, naga::back::wgsl::Error::Unimplemented(_)),
            "expected Unimplemented budget error for chained anonymous overrides, got: {err:?}"
        );
    }

    // Malformed OpSNegate(f32(1.0)) -> u32 must be rejected at import.
    {
        let mut b = new_compute_builder();
        let f32_ty = b.type_float(32, None);
        let u32_ty = b.type_int(32, 0);
        let c_f1 = b.constant_bit32(f32_ty, 1.0f32.to_bits());
        let _ = spec_op(&mut b, u32_ty, spirv::Op::SNegate, [Operand::IdRef(c_f1)]);
        let bytes = words_to_bytes(&b.module().assemble());
        let err = spv::parse_u8_slice(&bytes, &spv::Options::default()).unwrap_err();
        assert!(
            matches!(err, spv::Error::InvalidInnerType(_)),
            "expected InvalidInnerType for OpSNegate(f32) -> u32, got: {err:?}"
        );
    }

    // A deep linear chain (150 nested override-dependent unary ops) must hit the
    // recursion depth limit cleanly with a typed error instead of overflowing the stack.
    {
        let mut b = new_compute_builder();
        let void = b.type_void();
        let fn_ty = b.type_function(void, []);
        let u32_ty = b.type_int(32, 0);
        let mut cur = b.spec_constant_bit32(u32_ty, 1);
        b.decorate(cur, spirv::Decoration::SpecId, [Operand::LiteralBit32(0)]);
        for _ in 0..150 {
            cur = spec_op(&mut b, u32_ty, spirv::Op::Not, [Operand::IdRef(cur)]);
        }
        let ptr_priv = b.type_pointer(None, spirv::StorageClass::Private, u32_ty);
        let _priv_var = b.variable(ptr_priv, None, spirv::StorageClass::Private, Some(cur));
        let main = b
            .begin_function(void, None, spirv::FunctionControl::NONE, fn_ty)
            .unwrap();
        b.begin_block(None).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(spirv::ExecutionModel::GLCompute, main, "main", []);
        b.execution_mode(main, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

        let (module, info) = parse_and_validate(b);
        let err =
            naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
                .unwrap_err();
        assert!(
            matches!(err, naga::back::wgsl::Error::Unimplemented(_)),
            "expected Unimplemented recursion-limit error, got: {err:?}"
        );
    }

    // Many anonymous overrides sharing a single moderately large initializer must be bounded
    // by the cumulative pre-render budget instead of retaining O(N * M) text.
    {
        let mut module = naga::Module::default();
        let u32_ty = module.types.insert(
            naga::Type {
                name: None,
                inner: naga::TypeInner::Scalar(naga::Scalar::U32),
            },
            Default::default(),
        );
        let lit_1 = module.global_expressions.append(
            naga::Expression::Literal(naga::Literal::U32(1)),
            Default::default(),
        );
        let base_ov = module.overrides.append(
            naga::Override {
                name: Some("base_ov".into()),
                id: Some(0),
                ty: u32_ty,
                init: Some(lit_1),
            },
            Default::default(),
        );
        // 10-level shared DAG -> 2^11 - 1 = 2047 expanded nodes per anonymous override.
        let mut shared = module
            .global_expressions
            .append(naga::Expression::Override(base_ov), Default::default());
        for _ in 0..10 {
            shared = module.global_expressions.append(
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Add,
                    left: shared,
                    right: shared,
                },
                Default::default(),
            );
        }
        // 4 anonymous overrides sharing `shared` exceed the cumulative 4096-node budget (4 * 2047 = 8188).
        for _ in 0..4 {
            module.overrides.append(
                naga::Override {
                    name: None,
                    id: None,
                    ty: u32_ty,
                    init: Some(shared),
                },
                Default::default(),
            );
        }
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .expect("shared-init anonymous overrides should validate");
        let err =
            naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
                .unwrap_err();
        assert!(
            matches!(err, naga::back::wgsl::Error::Unimplemented(_)),
            "expected cumulative anonymous override budget error, got: {err:?}"
        );
    }
}
