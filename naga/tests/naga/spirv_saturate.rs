/*!
Test `spv::WriterFlags::SATURATE_F16_VECTOR_AS_MIN_MAX`.
*/

#![cfg(all(feature = "wgsl-in", spv_out))]

use naga::back::spv;
use rspirv::dr::Operand;
use spirv::{GlslStd450Op, Op};

/// Compile a shader that applies `saturate` to the uniform member `member`,
/// and return whether the SPIR-V writer used `NMin` and `NMax` rather than
/// `FClamp`.
///
/// Panic unless the module contains exactly one `FClamp`, or exactly one
/// `NMin` followed by one `NMax`.
#[track_caller]
fn saturate_as_min_max(member: &str, enable: bool) -> bool {
    let source = format!(
        "
        enable f16;

        struct Values {{
            v4h: vec4<f16>, v3h: vec3<f16>, v2h: vec2<f16>, h: f16,
            v4f: vec4<f32>, f: f32,
        }}
        @group(0) @binding(0) var<uniform> input: Values;
        @group(0) @binding(1) var<storage, read_write> output: Values;

        @compute @workgroup_size(1)
        fn main() {{
            output.{member} = saturate(input.{member});
        }}
        "
    );
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SHADER_FLOAT16,
    )
    .validate(&module)
    .unwrap();
    let mut options = spv::Options::default();
    options
        .flags
        .set(spv::WriterFlags::SATURATE_F16_VECTOR_AS_MIN_MAX, enable);
    let words = spv::write_vec(&module, &info, &options, None).unwrap();
    let module = rspirv::dr::load_words(words).unwrap();

    // The shader's only extended instructions come from `saturate`, so we
    // don't bother to check which instruction set each one belongs to.
    let ext_insts: Vec<u32> = module
        .functions
        .iter()
        .flat_map(|f| f.all_inst_iter())
        .filter(|inst| inst.class.opcode == Op::ExtInst)
        .map(|inst| match inst.operands[1] {
            Operand::LiteralExtInstInteger(op) => op,
            ref other => panic!("expected an extended instruction number, found {other:?}"),
        })
        .collect();
    match ext_insts[..] {
        [op] if op == GlslStd450Op::FClamp as u32 => false,
        [min, max] if min == GlslStd450Op::NMin as u32 && max == GlslStd450Op::NMax as u32 => true,
        _ => panic!("unexpected extended instructions: {ext_insts:?}"),
    }
}

#[test]
fn f16_vectors() {
    assert!(saturate_as_min_max("v4h", true));
    assert!(saturate_as_min_max("v3h", true));
    assert!(saturate_as_min_max("v2h", true));
}

#[test]
fn f16_scalar() {
    assert!(!saturate_as_min_max("h", true));
}

#[test]
fn f32() {
    assert!(!saturate_as_min_max("v4f", true));
    assert!(!saturate_as_min_max("f", true));
}

#[test]
fn flag_off() {
    assert!(!saturate_as_min_max("v4h", false));
}
