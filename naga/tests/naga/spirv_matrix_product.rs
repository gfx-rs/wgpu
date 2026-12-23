/*!
Test `spv::WriterFlags::REBUILD_MATRIX_PRODUCT_OPERAND`.
*/

#![cfg(all(feature = "wgsl-in", spv_out))]

use naga::back::spv;
use rspirv::dr::{Instruction, Operand};
use spirv::Op;

/// Compile a shader that stores `left * right` in a `result`, and return
/// whether the SPIR-V writer rebuilt the product's first operand.
///
/// The operands may refer to `m.mCxR`, for any matrix size `CxR`, and
/// `m.vN`, for any vector size `N`.
///
/// Panic unless the module contains exactly one matrix multiplication
/// instruction.
#[track_caller]
fn left_operand_rebuilt(result: &str, left: &str, right: &str, rebuild: bool) -> bool {
    let source = format!(
        "
        struct Matrices {{
            m2x2: mat2x2f, m2x3: mat2x3f, m2x4: mat2x4f,
            m3x2: mat3x2f, m3x3: mat3x3f, m3x4: mat3x4f,
            m4x2: mat4x2f, m4x3: mat4x3f, m4x4: mat4x4f,
            v2: vec2f, v3: vec3f, v4: vec4f,
        }}
        @group(0) @binding(0) var<storage> m: Matrices;
        @group(0) @binding(1) var<storage, read_write> output: {result};

        @compute @workgroup_size(1)
        fn main() {{
            output = {left} * {right};
        }}
        "
    );
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .unwrap();
    let mut options = spv::Options::default();
    options
        .flags
        .set(spv::WriterFlags::REBUILD_MATRIX_PRODUCT_OPERAND, rebuild);
    let words = spv::write_vec(&module, &info, &options, None).unwrap();
    let module = rspirv::dr::load_words(words).unwrap();

    let instructions: Vec<&Instruction> = module
        .functions
        .iter()
        .flat_map(|f| f.all_inst_iter())
        .collect();
    let products: Vec<&Instruction> = instructions
        .iter()
        .copied()
        .filter(|inst| {
            matches!(
                inst.class.opcode,
                Op::MatrixTimesMatrix
                    | Op::MatrixTimesVector
                    | Op::VectorTimesMatrix
                    | Op::MatrixTimesScalar
            )
        })
        .collect();
    let [product] = products[..] else {
        panic!(
            "expected one matrix multiplication, found {}",
            products.len()
        );
    };
    let Operand::IdRef(left_id) = product.operands[0] else {
        panic!("expected an id, found {:?}", product.operands[0]);
    };
    let left_definition = instructions
        .iter()
        .find(|inst| inst.result_id == Some(left_id))
        .expect("left operand should be defined in the function");
    left_definition.class.opcode == Op::CompositeConstruct
}

#[test]
fn square() {
    assert!(!left_operand_rebuilt("mat3x3f", "m.m3x3", "m.m3x3", true));
}

#[test]
fn non_square_left() {
    assert!(left_operand_rebuilt("mat2x3f", "m.m2x3", "m.m2x2", true));
}

#[test]
fn non_square_right() {
    assert!(left_operand_rebuilt("mat2x3f", "m.m3x3", "m.m2x3", true));
}

#[test]
fn non_square_both() {
    assert!(left_operand_rebuilt("mat3x3f", "m.m2x3", "m.m3x2", true));
}

#[test]
fn transposed_operands() {
    assert!(left_operand_rebuilt(
        "mat2x2f",
        "transpose(m.m2x3)",
        "transpose(m.m3x2)",
        true
    ));
}

#[test]
fn matrix_times_vector() {
    assert!(!left_operand_rebuilt("vec3f", "m.m2x3", "m.v2", true));
}

#[test]
fn vector_times_matrix() {
    assert!(!left_operand_rebuilt("vec2f", "m.v3", "m.m2x3", true));
}

#[test]
fn matrix_times_scalar() {
    assert!(!left_operand_rebuilt("mat2x3f", "m.m2x3", "2.0", true));
}

#[test]
fn scalar_times_matrix() {
    assert!(!left_operand_rebuilt("mat2x3f", "2.0", "m.m2x3", true));
}

#[test]
fn flag_off() {
    assert!(!left_operand_rebuilt(
        "mat2x2f",
        "transpose(m.m2x3)",
        "transpose(m.m3x2)",
        false
    ));
}
