//! Vulkan/SPIR-V QoI: direct f16 narrowing stores to storage buffers round to nearest-even.

use half::f16;
use wgpu::{Backends, DownlevelFlags, Features, Limits};
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
};

use super::{shader_input_output_test, InputStorageType, ShaderTest};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(F16_STORE_ROUNDING);
}

fn create_f16_store_rounding_test() -> Vec<ShaderTest> {
    // Ties and near-ties around +/-1.0 (ulp = 2^-10) and f16::MAX (ulp = 32.0) where
    // RTZ != RTE, staying below +/-Inf (poison under Vulkan's default `NotInf` without
    // `SignedZeroInfNanPreserve`).
    let tie_low = 1.0f32 + f32::powi(2.0, -11);
    let tie_high = 1.0f32 + 3.0 * f32::powi(2.0, -11);
    let above_tie = tie_low + f32::powi(2.0, -20);
    let below_tie = tie_low - f32::powi(2.0, -20);
    let inputs = [
        tie_low, tie_high, above_tie, below_tie, -tie_low, -tie_high, 65456.0, 65489.0,
    ];
    let expected: [u16; 8] = [
        0x3C00, 0x3C02, 0x3C01, 0x3C00, 0xBC00, 0xBC02, 0x7BFE, 0x7BFF,
    ];
    assert_eq!(expected, inputs.map(|x| f16::from_f32(x).to_bits()));

    vec![
        ShaderTest::new(
            "vec2 static".into(),
            "values: array<vec2<f32>, 4>".into(),
            "output[0] = vec2<f16>(input.values[0]); \
             output[1] = vec2<f16>(input.values[1]); \
             output[2] = vec2<f16>(input.values[2]); \
             output[3] = vec2<f16>(input.values[3]);"
                .into(),
            &inputs,
            &expected,
        )
        .header("enable f16;".into())
        .output_type("array<vec2<f16>, 4>".into()),
        ShaderTest::new(
            "scalar static".into(),
            "values: array<f32, 8>".into(),
            "output[0] = f16(input.values[0]); output[1] = f16(input.values[1]); \
             output[2] = f16(input.values[2]); output[3] = f16(input.values[3]); \
             output[4] = f16(input.values[4]); output[5] = f16(input.values[5]); \
             output[6] = f16(input.values[6]); output[7] = f16(input.values[7]);"
                .into(),
            &inputs,
            &expected,
        )
        .header("enable f16;".into())
        .output_type("array<f16, 8>".into()),
        // Runtime-sized `array<f16>` with a dynamic index.
        ShaderTest::new(
            "scalar runtime-sized".into(),
            "values: array<f32, 8>".into(),
            "for (var i = 0u; i < 8u; i++) { output[i] = f16(input.values[i]); }".into(),
            &inputs,
            &expected,
        )
        .header("enable f16;".into())
        .output_type("array<f16>".into()),
    ]
}

#[apply(gpu_test!)]
static F16_STORE_ROUNDING: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::SHADER_F16)
            .downlevel_flags(DownlevelFlags::COMPUTE_SHADERS)
            .limits(Limits::downlevel_defaults())
            // WGSL leaves f32 -> f16 rounding choice between adjacent representable
            // values unspecified (e.g. DX12 WARP rounds toward zero). This test
            // exercises Naga's SPIR-V `FPRoundingMode RTE` decoration on Vulkan.
            .skip(FailureCase::backend(Backends::all() - Backends::VULKAN)),
    )
    .run_async(|ctx| {
        shader_input_output_test(
            ctx,
            InputStorageType::Storage,
            create_f16_store_rounding_test(),
        )
    });
