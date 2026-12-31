//! Tests of loops whose `continuing` block uses values that the loop body computed.

use wgpu::{DownlevelFlags, Limits};

use crate::shader::{shader_input_output_test, InputStorageType, ShaderTest};
use wgpu_test::{apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(CONTINUING_USES_BODY_VALUES);
}

fn create_continuing_tests() -> Vec<ShaderTest> {
    let members = String::from("limit: u32");
    let limit = 4u32;

    vec![
        ShaderTest::new(
            String::from("comparison, then store to its operand"),
            members.clone(),
            String::from(
                "
                var i = 0u;
                loop {
                    let more = i < input.limit;
                    i += 1u;
                    continuing {
                        break if !more;
                    }
                }
                output[0] = i;
                ",
            ),
            &[limit],
            &[5u32],
        ),
        ShaderTest::new(
            String::from("load, then store to the same variable"),
            members.clone(),
            String::from(
                "
                var i = 0u;
                var sum = 0u;
                loop {
                    if i >= input.limit {
                        break;
                    }
                    let old = i;
                    i += 1u;
                    continuing {
                        sum += old;
                    }
                }
                output[0] = sum;
                ",
            ),
            &[limit],
            &[6u32],
        ),
        ShaderTest::new(
            String::from("function call result"),
            members.clone(),
            String::from(
                "
                var i = 0u;
                loop {
                    let doubled = double(i);
                    i += 1u;
                    continuing {
                        break if doubled >= input.limit;
                    }
                }
                output[0] = i;
                ",
            ),
            &[limit],
            &[3u32],
        )
        .header(String::from("fn double(x: u32) -> u32 { return x * 2u; }")),
        ShaderTest::new(
            String::from("atomic result"),
            members,
            String::from(
                "
                loop {
                    let old = atomicAdd(&counter, 1u);
                    continuing {
                        break if old >= input.limit;
                    }
                }
                output[0] = atomicLoad(&counter);
                ",
            ),
            &[limit],
            &[5u32],
        )
        .header(String::from("var<workgroup> counter: atomic<u32>;")),
    ]
}

/// See <https://github.com/gfx-rs/wgpu/issues/4558>.
#[apply(gpu_test!)]
static CONTINUING_USES_BODY_VALUES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(DownlevelFlags::COMPUTE_SHADERS)
            .limits(Limits::downlevel_defaults()),
    )
    .run_async(|ctx| {
        shader_input_output_test(ctx, InputStorageType::Storage, create_continuing_tests())
    });
