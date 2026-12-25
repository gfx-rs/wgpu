use wgpu::{DownlevelFlags, Limits};

use crate::shader::{shader_input_output_test, InputStorageType, ShaderTest};
use wgpu_test::{apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(DYNAMIC_VECTOR_COMPONENT_STORE);
}

/// Regression test for FXC rejecting a store to a vector component selected by a runtime index.
/// See <https://github.com/gfx-rs/wgpu/issues/4460>.
#[apply(gpu_test!)]
static DYNAMIC_VECTOR_COMPONENT_STORE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(DownlevelFlags::COMPUTE_SHADERS)
            .limits(Limits::downlevel_defaults())
            .force_fxc(true),
    )
    .run_async(|ctx| {
        shader_input_output_test(
            ctx,
            InputStorageType::Storage,
            create_dynamic_vector_component_store_tests(),
        )
    });

fn create_dynamic_vector_component_store_tests() -> Vec<ShaderTest> {
    (0..4)
        .map(|index| {
            let mut stored = [10, 20, 30, 40];
            stored[index] = 1;
            let mut incremented = [10, 20, 30, 40];
            incremented[..=index]
                .iter_mut()
                .for_each(|value| *value += 1);

            ShaderTest::new(
                format!("store to component {index}"),
                String::from("index: u32"),
                String::from(
                    "
                        var function_vec = vec4u(10u, 20u, 30u, 40u);
                        function_vec[input.index] = 1u;
                        output[0] = function_vec;

                        private_vec = vec4u(10u, 20u, 30u, 40u);
                        for (var i = 0u; i <= input.index; i++) {
                            private_vec[i] += 1u;
                        }
                        output[1] = private_vec;
                    ",
                ),
                &[index as u32],
                &[stored, incremented],
            )
            .header(String::from("var<private> private_vec: vec4u;"))
            .output_type(String::from("array<vec4u>"))
        })
        .collect()
}
