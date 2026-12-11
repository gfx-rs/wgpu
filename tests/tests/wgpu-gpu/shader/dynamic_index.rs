//! Indices the shader compiler cannot fold. The Metal compiler for Intel GPUs
//! misreads such columns of a copied `matCx3<f32>`, and loses or fails on
//! such stores to a `vecN<bool>`.

use std::fmt::Write;

use wgpu::{DownlevelFlags, Limits};
use wgpu_test::{apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters};

use crate::shader::{shader_input_output_test, InputStorageType, ShaderTest, MAX_BUFFER_SIZE};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(DYNAMIC_INDEX);
}

#[apply(gpu_test!)]
static DYNAMIC_INDEX: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(DownlevelFlags::COMPUTE_SHADERS)
            .limits(Limits::downlevel_defaults()),
    )
    .run_async(|ctx| shader_input_output_test(ctx, InputStorageType::Storage, create_tests()));

fn create_tests() -> Vec<ShaderTest> {
    // Word `n` of the input holds `n`.
    let input_values: Vec<_> = (0..(MAX_BUFFER_SIZE as u32 / 4)).collect();
    let mut tests = Vec::new();

    for columns in 2..=4_u32 {
        // The matrix fills `4 * columns` words, so `first` holds that many.
        let members = format!("matrix: mat{columns}x3<f32>, first: u32,");
        let base = 4 * columns;

        let mut value = String::from("let copy = input.matrix;\n");
        let mut variable = String::from("var copy = input.matrix;\n");
        let mut member = String::from("let copy = input;\n");
        let mut expected = Vec::new();
        for column in 0..columns {
            let index = format!("input.first - {}u", base - column);
            for (row, component) in ["x", "y", "z"].into_iter().enumerate() {
                let output = column * 3 + row as u32;
                writeln!(
                    value,
                    "output[{output}] = bitcast<u32>(copy[{index}].{component});"
                )
                .unwrap();
                writeln!(
                    variable,
                    "output[{output}] = bitcast<u32>(copy[{index}].{component});"
                )
                .unwrap();
                writeln!(
                    member,
                    "let m{output} = copy.matrix; output[{output}] = bitcast<u32>(m{output}[{index}].{component});"
                )
                .unwrap();
                expected.push(column * 4 + row as u32);
            }
        }

        for (kind, body) in [("value", value), ("variable", variable), ("member", member)] {
            tests.push(ShaderTest::new(
                format!("mat{columns}x3<f32> column read from a copied {kind}"),
                members.clone(),
                body,
                &input_values,
                &expected,
            ));
        }
    }

    for size in 2..=4_u32 {
        for target in 0..size {
            // `zero` holds 0, so `zero + n` is `n`.
            let other = (target + 1) % size;
            let mut body = format!(
                "var flags = vec{size}<bool>();
                flags[input.zero + {target}u] = input.zero == 0u;
                flags[input.zero + {other}u] = input.zero == 1u;\n"
            );
            let mut expected = Vec::new();
            for component in 0..size {
                writeln!(body, "output[{component}] = u32(flags[{component}]);").unwrap();
                expected.push(u32::from(component == target));
            }
            tests.push(ShaderTest::new(
                format!("vec{size}<bool> store to component {target}"),
                String::from("zero: u32,"),
                body,
                &input_values,
                &expected,
            ));
        }
    }

    tests
}
