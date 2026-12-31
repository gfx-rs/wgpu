use wgpu::{DownlevelFlags, Limits};

use crate::shader::{shader_input_output_test, InputStorageType, ShaderTest};
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        NUMERIC_BUILTINS,
        INT64_LITERALS,
        INT64_ATOMIC_MIN_MAX,
        INT64_ATOMIC_ALL_OPS,
        FLOAT32_ATOMIC,
    ]);
}

fn create_numeric_builtin_test() -> Vec<ShaderTest> {
    let mut tests = Vec::new();

    #[rustfmt::skip]
    let clamp_values: &[(f32, f32, f32, &[f32])] = &[
        // value - low - high - valid outputs

        // normal clamps
        (   20.0,  0.0,  10.0,  &[10.0]),
        (  -10.0,  0.0,  10.0,  &[0.0]),
        (    5.0,  0.0,  10.0,  &[5.0]),

        // med-of-three or min/max
        (    3.0,  2.0,  1.0,   &[1.0, 2.0]),
    ];

    for &(input, low, high, output) in clamp_values {
        let mut test = ShaderTest::new(
            format!("clamp({input}, {low}, {high}) == {output:?}"),
            String::from("value: f32, low: f32, high: f32"),
            String::from("output[0] = bitcast<u32>(clamp(input.value, input.low, input.high));"),
            &[input, low, high],
            &[output[0]],
        );
        for &extra in &output[1..] {
            test = test.extra_output_values(&[extra]);
        }

        tests.push(test);
    }

    // GLSL ES declares `bitCount`, `findLSB` and `findMSB` as returning `lowp int`.
    // Their results must still be converted and used at 32 bits.
    tests.push(ShaderTest::new(
        String::from("bit builtins keep 32-bit results"),
        String::from("zero: u32, two: u32, bit30: u32"),
        String::from(
            "
            output[0] = firstTrailingBit(input.zero);
            output[1] = firstLeadingBit(input.zero);
            output[2] = bitcast<u32>(firstTrailingBit(i32(input.zero)));
            output[3] = bitcast<u32>(firstLeadingBit(i32(input.zero)));
            output[4] = countOneBits(input.two) << 16u;
            output[5] = countTrailingZeros(input.two) << 16u;
            output[6] = countLeadingZeros(input.bit30) << 16u;
            output[7] = bitcast<u32>(countOneBits(i32(input.two)) << 16u);
            output[8] = bitcast<u32>(countTrailingZeros(i32(input.two)) << 16u);
            output[9] = bitcast<u32>(countLeadingZeros(i32(input.bit30)) << 16u);
            output[10] = firstTrailingBit(vec2(input.zero)).y;
            output[11] = firstLeadingBit(vec3(input.zero)).z;
            output[12] = bitcast<u32>(firstTrailingBit(vec4(i32(input.zero))).w);
            output[13] = (countOneBits(vec2(input.two)) << vec2(16u)).y;
            output[14] = (countTrailingZeros(vec3(input.two)) << vec3(16u)).z;
            output[15] = (countLeadingZeros(vec4(input.bit30)) << vec4(16u)).w;
            ",
        ),
        &[0u32, 2, 1 << 30],
        &[
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            1 << 16,
            1 << 16,
            1 << 16,
            1 << 16,
            1 << 16,
            1 << 16,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            1 << 16,
            1 << 16,
            1 << 16,
        ],
    ));

    tests
}

#[apply(gpu_test!)]
static NUMERIC_BUILTINS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(DownlevelFlags::COMPUTE_SHADERS)
            .limits(Limits::downlevel_defaults()),
    )
    .run_async(|ctx| {
        shader_input_output_test(
            ctx,
            InputStorageType::Storage,
            create_numeric_builtin_test(),
        )
    });

/// Regression test for DXC truncating 64-bit integer literals and treating signed
/// comparisons against zero as unsigned under HLSL 2018.
/// See https://github.com/gfx-rs/wgpu/issues/10572.
#[apply(gpu_test!)]
static INT64_LITERALS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::SHADER_INT64)
            .downlevel_flags(DownlevelFlags::COMPUTE_SHADERS)
            .limits(Limits::downlevel_defaults()),
    )
    .run_async(|ctx| {
        let expected: Vec<u32> = [
            1u64 << 31,
            1u64 << 32,
            u64::MAX,
            i64::MAX as u64,
            i64::MIN as u64,
            -5_000_000_000i64 as u64,
            1,
            1,
            1,
        ]
        .into_iter()
        .flat_map(|value| [value as u32, (value >> 32) as u32])
        .collect();
        let test = ShaderTest::new(
            "int64 literals".into(),
            "value: i64".into(),
            r#"
                put_i(0u, 2147483648li);
                put_i(1u, 4294967296li);
                put_u(2u, 18446744073709551615lu);
                put_i(3u, 9223372036854775807li);
                put_i(4u, ~9223372036854775807li);
                put_i(5u, -5000000000li);
                put_i(6u, select(0li, 1li, input.value < 0li));
                put_i(7u, select(0li, 1li, 0li > input.value));
                put_i(8u, select(0li, 1li, input.value <= 0li));
            "#
            .into(),
            &[-1i64],
            &expected,
        )
        .header(
            r#"
                fn put_i(index: u32, value: i64) {
                    output[index] = vec2<u32>(u32(value), u32(value >> 32u));
                }
                fn put_u(index: u32, value: u64) {
                    output[index] = vec2<u32>(u32(value), u32(value >> 32u));
                }
            "#
            .into(),
        )
        .output_type("array<vec2<u32>>".into())
        .enable("wgpu_int64");
        shader_input_output_test(ctx, InputStorageType::Storage, vec![test])
    });

fn create_int64_atomic_min_max_test() -> Vec<ShaderTest> {
    let mut tests = Vec::new();

    let test = ShaderTest::new(
        "atomicMax".into(),
        "value: u64".into(),
        "atomicMin(&output, 0lu); atomicMax(&output, 2lu);".into(),
        &[0],
        &[2],
    )
    .output_type("atomic<u64>".into());

    tests.push(test);

    let test = ShaderTest::new(
        "atomicMin".into(),
        "value: u64".into(),
        "atomicMax(&output, 100lu); atomicMin(&output, 4lu);".into(),
        &[0],
        &[4],
    )
    .output_type("atomic<u64>".into());

    tests.push(test);

    tests
        .into_iter()
        .map(|test| test.enable("wgpu_int64"))
        .collect()
}

#[apply(gpu_test!)]
static INT64_ATOMIC_MIN_MAX: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::SHADER_INT64 | wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX)
            .downlevel_flags(DownlevelFlags::COMPUTE_SHADERS)
            .limits(Limits::downlevel_defaults()),
    )
    .run_async(|ctx| {
        shader_input_output_test(
            ctx,
            InputStorageType::Storage,
            create_int64_atomic_min_max_test(),
        )
    });

fn create_int64_atomic_all_ops_test() -> Vec<ShaderTest> {
    let mut tests = Vec::new();

    let test = ShaderTest::new(
        "atomicAdd".into(),
        "value: u64".into(),
        "atomicStore(&output, 0lu); atomicAdd(&output, 1lu); atomicAdd(&output, 1lu);".into(),
        &[0],
        &[2],
    )
    .output_type("atomic<u64>".into());

    tests.push(test);

    let test = ShaderTest::new(
        "atomicAnd".into(),
        "value: u64".into(),
        "atomicStore(&output, 31lu); atomicAnd(&output, 30lu); atomicAnd(&output, 3lu);".into(),
        &[0],
        &[2],
    )
    .output_type("atomic<u64>".into());

    tests.push(test);

    let test = ShaderTest::new(
        "atomicOr".into(),
        "value: u64".into(),
        "atomicStore(&output, 0lu); atomicOr(&output, 3lu); atomicOr(&output, 6lu);".into(),
        &[0],
        &[7],
    )
    .output_type("atomic<u64>".into());

    tests.push(test);

    tests
        .into_iter()
        .map(|test| test.enable("wgpu_int64"))
        .collect()
}

#[apply(gpu_test!)]
static INT64_ATOMIC_ALL_OPS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::SHADER_INT64 | wgpu::Features::SHADER_INT64_ATOMIC_ALL_OPS)
            .downlevel_flags(DownlevelFlags::COMPUTE_SHADERS)
            .limits(Limits::downlevel_defaults()),
    )
    .run_async(|ctx| {
        shader_input_output_test(
            ctx,
            InputStorageType::Storage,
            create_int64_atomic_all_ops_test(),
        )
    });

fn create_float32_atomic_test() -> Vec<ShaderTest> {
    let mut tests = Vec::new();

    let test = ShaderTest::new(
        "atomicAdd".into(),
        "value: f32".into(),
        "atomicStore(&output, 0.0); atomicAdd(&output, -0.50); atomicAdd(&output, 1.75);".into(),
        &[0_f32],
        &[1.25_f32],
    )
    .output_type("atomic<f32>".into());

    tests.push(test);

    let test = ShaderTest::new(
        "atomicAdd".into(),
        "value: f32".into(),
        "atomicStore(&output, 0.0); atomicSub(&output, -2.5); atomicSub(&output, 3.0);".into(),
        &[0_f32],
        &[-0.5_f32],
    )
    .output_type("atomic<f32>".into());

    tests.push(test);

    tests
}

#[apply(gpu_test!)]
static FLOAT32_ATOMIC: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::SHADER_FLOAT32_ATOMIC)
            .downlevel_flags(DownlevelFlags::COMPUTE_SHADERS)
            .limits(Limits::downlevel_defaults())
            // On some CI runners, the paravirtualized device's compiler only builds
            // pipelines with `atomic<float>` operations when fast math is enabled.
            .expect_fail(
                FailureCase::backend_adapter(
                    wgpu::Backends::METAL,
                    "Apple Paravirtual device", // CI on M1
                )
                .panic("Compilation failed")
                .flaky(),
            ),
    )
    .run_async(|ctx| {
        shader_input_output_test(ctx, InputStorageType::Storage, create_float32_atomic_test())
    });

// See https://github.com/gfx-rs/wgpu/issues/5276
/*
fn create_int64_polyfill_test() -> Vec<ShaderTest> {
    let mut tests = Vec::new();

    let u64_clz_values: &[(u64, u32)] = &[
        (u64::MAX, 0),
        (1, 63),
        (2, 62),
        (3, 62),
        (1 << 63, 0),
        (1 << 62, 1),
        (0, 64),
    ];

    for &(input, output) in u64_clz_values {
        let test = ShaderTest::new(
            format!("countLeadingZeros({input}lu) == {output:?}"),
            String::from("value: u64"),
            String::from("output[0] = u32(countLeadingZeros(input.value));"),
            &[input],
            &[output],
        );

        tests.push(test);
    }

    let i64_clz_values: &[(i64, u32)] = &[
        (i64::MAX, 1),
        (i64::MIN, 0),
        (1, 63),
        (1 << 62, 1),
        (-1 << 62, 0),
        (0, 64),
        (-1, 0),
    ];

    for &(input, output) in i64_clz_values {
        let test = ShaderTest::new(
            format!("countLeadingZeros({input}li) == {output:?}"),
            String::from("value: i64"),
            String::from("output[0] = u32(countLeadingZeros(input.value));"),
            &[input],
            &[output],
        );

        tests.push(test);
    }

    let u64_flb_values: &[(u64, u32)] = &[
        (u64::MAX, 63),
        (1, 0),
        (2, 1),
        (3, 1),
        (1 << 63, 63),
        (1 << 62, 62),
        (0, u32::MAX),
    ];

    for &(input, output) in u64_flb_values {
        let test = ShaderTest::new(
            format!("firstLeadingBit({input}lu) == {output:?}"),
            String::from("value: u64"),
            String::from("output[0] = u32(firstLeadingBit(input.value));"),
            &[input],
            &[output],
        );

        tests.push(test);
    }

    let i64_flb_values: &[(i64, u32)] = &[
        (i64::MAX, 62),
        (i64::MIN, 62),
        (1, 0),
        (1 << 62, 62),
        (-1 << 62, 61),
        (0, u32::MAX),
        (-1, u32::MAX),
    ];

    for &(input, output) in i64_flb_values {
        let test = ShaderTest::new(
            format!("firstLeadingBit({input}li) == {output:?}"),
            String::from("value: i64"),
            String::from("output[0] = u32(firstLeadingBit(input.value));"),
            &[input],
            &[output],
        );

        tests.push(test);
    }

    tests
}

#[apply(gpu_test!)]
static INT64_POLYFILL: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::SHADER_INT64)
            .downlevel_flags(DownlevelFlags::COMPUTE_SHADERS)
            .limits(Limits::downlevel_defaults()),
    )
    .run_async(|ctx| {
        shader_input_output_test(ctx, InputStorageType::Storage, create_int64_polyfill_test())
    });
*/
