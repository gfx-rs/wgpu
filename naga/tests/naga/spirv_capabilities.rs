/*!
Test SPIR-V backend capability checks.
*/

#![cfg(all(feature = "wgsl-in", spv_out))]

use spirv::Capability as Ca;

use rspirv::binary::Disassemble;

fn capabilities_used(source: &str) -> naga::FastIndexSet<Ca> {
    use naga::back::spv;
    use naga::valid;

    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| {
        panic!(
            "expected WGSL to parse successfully:\n{}",
            e.emit_to_string(source)
        );
    });

    let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
        .validate(&module)
        .expect("validation failed");

    let mut words = vec![];
    let mut writer = spv::Writer::new(&spv::Options::default()).unwrap();
    writer
        .write(&module, &info, None, &None, &mut words)
        .unwrap();
    writer.get_capabilities_used().clone()
}

fn require(capabilities: &[Ca], source: &str) {
    require_and_forbid(capabilities, &[], source);
}

fn require_and_forbid(required: &[Ca], forbidden: &[Ca], source: &str) {
    let caps_used = capabilities_used(source);

    let missing_caps: Vec<_> = required
        .iter()
        .filter(|&cap| !caps_used.contains(cap))
        .cloned()
        .collect();
    if !missing_caps.is_empty() {
        panic!("shader code should have requested these caps: {missing_caps:?}\n\n{source}");
    }

    let forbidden_caps: Vec<_> = forbidden
        .iter()
        .filter(|&cap| caps_used.contains(cap))
        .cloned()
        .collect();
    if !forbidden_caps.is_empty() {
        panic!("shader code should not have requested these caps: {forbidden_caps:?}\n\n{source}");
    }
}

#[test]
fn sampler1d() {
    require(
        &[Ca::Sampled1D],
        r#"
        @group(0) @binding(0)
        var image_1d: texture_1d<f32>;
    "#,
    );
}

#[test]
fn storage1d() {
    require(
        &[Ca::Image1D],
        r#"
        @group(0) @binding(0)
        var image_1d: texture_storage_1d<rgba8unorm,write>;
    "#,
    );
}

#[test]
fn cube_array() {
    // ImageCubeArray is only for storage cube array images, which WGSL doesn't
    // support
    require_and_forbid(
        &[Ca::SampledCubeArray],
        &[Ca::ImageCubeArray],
        r#"
        @group(0) @binding(0)
        var image_cube: texture_cube_array<f32>;
    "#,
    );
}

#[test]
fn image_queries() {
    require(
        &[Ca::ImageQuery],
        r#"
        fn f(i: texture_2d<f32>) -> vec2<u32> {
            return textureDimensions(i);
        }
    "#,
    );
    require(
        &[Ca::ImageQuery],
        r#"
        fn f(i: texture_2d_array<f32>) -> u32 {
            return textureNumLayers(i);
        }
    "#,
    );
    require(
        &[Ca::ImageQuery],
        r#"
        fn f(i: texture_2d<f32>) -> u32 {
            return textureNumLevels(i);
        }
    "#,
    );
    require(
        &[Ca::ImageQuery],
        r#"
        fn f(i: texture_multisampled_2d<f32>) -> u32 {
            return textureNumSamples(i);
        }
    "#,
    );
}

#[test]
fn sample_rate_shading() {
    require(
        &[Ca::SampleRateShading],
        r#"
        @fragment
        fn f(@location(0) @interpolate(perspective, sample) x: f32) { }
    "#,
    );

    require(
        &[Ca::SampleRateShading],
        r#"
        @fragment
        fn f(@builtin(sample_index) x: u32) { }
    "#,
    );
}

#[test]
fn barycentrics() {
    require(
        &[Ca::FragmentBarycentricKHR],
        r#"
        @fragment
        fn f(@builtin(barycentric) x: vec3<f32>) { }
    "#,
    );
}

#[test]
fn geometry() {
    require(
        &[Ca::Geometry],
        r#"
        enable primitive_index;
        @fragment
        fn f(@builtin(primitive_index) x: u32) { }
    "#,
    );
}

#[test]
fn storage_image_formats() {
    require_and_forbid(
        &[Ca::Shader],
        &[Ca::StorageImageExtendedFormats],
        r#"
            @group(0) @binding(0)
            var image_rg32f: texture_storage_2d<rgba16uint, read>;
        "#,
    );

    require(
        &[Ca::StorageImageExtendedFormats],
        r#"
            @group(0) @binding(0)
            var image_rg32f: texture_storage_2d<rg32float, read>;
        "#,
    );
}

#[test]
fn float64() {
    require(
        &[Ca::Float64],
        r#"
            enable wgpu_f64;
            fn f(x: f64) -> f64 {
                return x;
            }
        "#,
    );
}

#[test]
fn int64() {
    require(
        &[Ca::Int64],
        r#"
            fn f(x: i64) -> i64 {
                return x;
            }
        "#,
    );
    require(
        &[Ca::Int64],
        r#"
            fn f(x: u64) -> u64 {
                return x;
            }
        "#,
    );
}

#[test]
fn float16() {
    require(&[Ca::Float16], "enable f16; fn f(x: f16) { }");
}

#[test]
fn f16_io_capabilities() {
    let source = r#"
        enable f16;
        
        struct VertexOutput {
            @location(0) color: vec3<f16>,
        }
        
        @fragment  
        fn main(input: VertexOutput) -> @location(0) vec4<f16> {
            return vec4<f16>(input.color, f16(1.0));
        }
    "#;

    use naga::back::spv;
    use naga::valid;

    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
        .validate(&module)
        .unwrap();

    // Test native path: use_storage_input_output_16 = true
    let options_native = spv::Options {
        use_storage_input_output_16: true,
        ..Default::default()
    };

    let mut words_native = vec![];
    let mut writer_native = spv::Writer::new(&options_native).unwrap();
    writer_native
        .write(&module, &info, None, &None, &mut words_native)
        .unwrap();
    let caps_native = writer_native.get_capabilities_used();

    // Should include `StorageInputOutput16` for native `f16` I/O
    assert!(caps_native.contains(&Ca::StorageInputOutput16));

    // Test polyfill path: use_storage_input_output_16 = false
    let options_polyfill = spv::Options {
        use_storage_input_output_16: false,
        ..Default::default()
    };

    let mut words_polyfill = vec![];
    let mut writer_polyfill = spv::Writer::new(&options_polyfill).unwrap();
    writer_polyfill
        .write(&module, &info, None, &None, &mut words_polyfill)
        .unwrap();
    let caps_polyfill = writer_polyfill.get_capabilities_used();

    // Should not include `StorageInputOutput16` when polyfilled
    assert!(!caps_polyfill.contains(&Ca::StorageInputOutput16));

    // But should still include the basic `f16` capabilities
    assert!(caps_polyfill.contains(&Ca::Float16));
}

#[test]
fn f16_io_polyfill_codegen() {
    let source = r#"
        enable f16;

        struct F16IO {
            @location(0) scalar_f16: f16,
            @location(1) scalar_f32: f32,
            @location(2) vec2_f16: vec2<f16>,
            @location(3) vec2_f32: vec2<f32>,
        }

        @fragment
        fn main(input: F16IO) -> F16IO {
            var output = input;
            output.scalar_f16 = input.scalar_f16 + 1.0h;
            output.vec2_f16.x = input.vec2_f16.y;
            return output;
        }
    "#;

    use naga::{back::spv, valid};

    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
        .validate(&module)
        .unwrap();

    // Test Native Path
    let options_native = spv::Options {
        use_storage_input_output_16: true,
        ..Default::default()
    };
    let mut words_native = vec![];
    let mut writer_native = spv::Writer::new(&options_native).unwrap();
    writer_native
        .write(&module, &info, None, &None, &mut words_native)
        .unwrap();
    let caps_native = writer_native.get_capabilities_used();
    let dis_native = rspirv::dr::load_words(words_native).unwrap().disassemble();

    // Native path must request the capability and must NOT have conversions.
    assert!(caps_native.contains(&Ca::StorageInputOutput16));
    assert!(!dis_native.contains("OpFConvert"));

    // Test Polyfill Path
    let options_polyfill = spv::Options {
        use_storage_input_output_16: false,
        ..Default::default()
    };
    let mut words_polyfill = vec![];
    let mut writer_polyfill = spv::Writer::new(&options_polyfill).unwrap();
    writer_polyfill
        .write(&module, &info, None, &None, &mut words_polyfill)
        .unwrap();
    let caps_polyfill = writer_polyfill.get_capabilities_used();
    let dis_polyfill = rspirv::dr::load_words(words_polyfill)
        .unwrap()
        .disassemble();

    // Polyfill path should request the capability but not have conversions.
    assert!(!caps_polyfill.contains(&Ca::StorageInputOutput16));
    assert!(dis_polyfill.contains("OpFConvert"));

    // Should have 2 input conversions, and 2 output conversions
    let fconvert_count = dis_polyfill.matches("OpFConvert").count();
    assert_eq!(
        fconvert_count, 4,
        "Expected 4 OpFConvert instructions for polyfilled I/O"
    );
}

fn compile_spv(
    source: &str,
    options: &naga::back::spv::Options<'_>,
) -> (Vec<u32>, naga::FastIndexSet<Ca>, String) {
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| {
        panic!(
            "expected WGSL to parse successfully:\n{}",
            e.emit_to_string(source)
        );
    });

    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .expect("validation failed");

    let mut words = vec![];
    let mut writer = naga::back::spv::Writer::new(options).unwrap();
    writer
        .write(&module, &info, None, &None, &mut words)
        .unwrap();
    let caps = writer.get_capabilities_used().clone();
    let dis = rspirv::dr::load_words(words.clone())
        .expect("Produced invalid SPIR-V")
        .disassemble();
    (words, caps, dis)
}

fn validate_spv_words(words: &[u32], target_env: &str) {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }

    let mut child = Command::new("spirv-val")
        .args(["--target-env", target_env])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("Failed to execute spirv-val");

    child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "spirv-val ({target_env}) rejected naga output:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn demote_to_helper_invocation() {
    let source = r#"
        @fragment
        fn main(@location(0) cond: f32) -> @location(0) vec4<f32> {
            var out = vec4<f32>(1.0);
            if cond < 0.0 {
                discard;
                out = vec4<f32>(0.5);
            }
            return out;
        }
    "#;

    let opts_16 = naga::back::spv::Options {
        lang_version: (1, 6),
        ..Default::default()
    };
    let (words_16, caps_16, dis_16) = compile_spv(source, &opts_16);
    assert!(caps_16.contains(&Ca::DemoteToHelperInvocation));
    assert!(dis_16.contains("OpDemoteToHelperInvocation"));
    assert!(!dis_16.contains("OpKill"));
    assert!(!dis_16.contains("SPV_EXT_demote_to_helper_invocation"));
    validate_spv_words(&words_16, "vulkan1.3");

    let opts_10 = naga::back::spv::Options {
        lang_version: (1, 0),
        ..Default::default()
    };
    let (words_10, caps_10, dis_10) = compile_spv(source, &opts_10);
    assert!(caps_10.contains(&Ca::DemoteToHelperInvocation));
    assert!(dis_10.contains("OpDemoteToHelperInvocation"));
    assert!(dis_10.contains("SPV_EXT_demote_to_helper_invocation"));
    validate_spv_words(&words_10, "vulkan1.0");

    let opts_fallback = naga::back::spv::Options {
        lang_version: (1, 0),
        capabilities: Some([Ca::Shader].into_iter().collect()),
        ..Default::default()
    };
    let (words_fb, caps_fb, dis_fb) = compile_spv(source, &opts_fallback);
    assert!(!caps_fb.contains(&Ca::DemoteToHelperInvocation));
    assert!(dis_fb.contains("OpKill"));
    assert!(!dis_fb.contains("OpDemoteToHelperInvocation"));
    validate_spv_words(&words_fb, "vulkan1.0");
}

#[cfg_attr(miri, ignore)]
#[test]
fn binding_array_indexing_capabilities_and_non_uniform() {
    let source = r#"
        enable wgpu_binding_array;
        struct UniformIdx { idx: u32 }
        struct UniformBuf { val: u32 }
        struct StorageBuf { data: array<u32> }

        @group(0) @binding(0) var textures: binding_array<texture_2d<f32>, 4>;
        @group(0) @binding(1) var samplers: binding_array<sampler, 4>;
        @group(0) @binding(2) var storage_imgs: binding_array<texture_storage_2d<rgba8unorm, write>, 4>;
        @group(0) @binding(3) var<storage, read> storage_bufs: binding_array<StorageBuf, 4>;
        @group(0) @binding(4) var<uniform> uniform_bufs: binding_array<UniformBuf, 4>;
        @group(0) @binding(5) var<uniform> u: UniformIdx;

        @fragment
        fn main(@location(0) @interpolate(flat) non_u: u32) -> @location(0) vec4<f32> {
            let a = textureSample(textures[u.idx], samplers[0], vec2<f32>(0.5));
            let b = textureSample(textures[non_u], samplers[0], vec2<f32>(0.5));
            let c = textureSample(textures[0], samplers[non_u], vec2<f32>(0.5));
            textureStore(storage_imgs[u.idx], vec2<i32>(0), a);
            textureStore(storage_imgs[non_u], vec2<i32>(0), b);
            let len_u = arrayLength(&storage_bufs[u.idx].data);
            let len_nu = arrayLength(&storage_bufs[non_u].data);
            let ub_u = uniform_bufs[u.idx].val;
            let ub_nu = uniform_bufs[non_u].val;
            return a + b + c + vec4<f32>(f32(len_u + len_nu + ub_u + ub_nu));
        }
    "#;

    let opts_11 = naga::back::spv::Options {
        lang_version: (1, 1),
        ..Default::default()
    };
    let (words_11, caps_11, dis_11) = compile_spv(source, &opts_11);
    for expected in [
        Ca::SampledImageArrayDynamicIndexing,
        Ca::SampledImageArrayNonUniformIndexing,
        Ca::StorageImageArrayDynamicIndexing,
        Ca::StorageImageArrayNonUniformIndexing,
        Ca::StorageBufferArrayDynamicIndexing,
        Ca::StorageBufferArrayNonUniformIndexing,
        Ca::UniformBufferArrayDynamicIndexing,
        Ca::UniformBufferArrayNonUniformIndexing,
        Ca::ShaderNonUniform,
    ] {
        assert!(
            caps_11.contains(&expected),
            "missing capability {expected:?}"
        );
    }
    assert!(!caps_11.contains(&Ca::RuntimeDescriptorArray));
    assert!(dis_11.contains("SPV_EXT_descriptor_indexing"));
    validate_spv_words(&words_11, "vulkan1.1");

    // Verify both non-uniform OpSampledImage results and the non-uniform OpArrayLength
    // access chain carry NonUniform decorations.
    let non_uniform_ids: naga::FastHashSet<&str> = dis_11
        .lines()
        .filter_map(|line| {
            let rest = line.strip_prefix("OpDecorate ")?;
            rest.strip_suffix(" NonUniform")
        })
        .collect();
    let sampled_image_ids: Vec<&str> = dis_11
        .lines()
        .filter(|line| line.contains("= OpSampledImage "))
        .map(|line| line.split_whitespace().next().unwrap())
        .collect();
    assert_eq!(sampled_image_ids.len(), 3);
    assert!(!non_uniform_ids.contains(sampled_image_ids[0]));
    assert!(non_uniform_ids.contains(sampled_image_ids[1]));
    assert!(non_uniform_ids.contains(sampled_image_ids[2]));

    let array_len_ptrs: Vec<&str> = dis_11
        .lines()
        .filter(|line| line.contains("= OpArrayLength "))
        .map(|line| line.split_whitespace().nth(4).unwrap())
        .collect();
    assert_eq!(array_len_ptrs.len(), 2);
    assert!(!non_uniform_ids.contains(array_len_ptrs[0]));
    assert!(non_uniform_ids.contains(array_len_ptrs[1]));

    let opts_16 = naga::back::spv::Options {
        lang_version: (1, 6),
        ..Default::default()
    };
    let (words_16, _, dis_16) = compile_spv(source, &opts_16);
    assert!(!dis_16.contains("SPV_EXT_descriptor_indexing"));
    validate_spv_words(&words_16, "vulkan1.3");
}

#[cfg_attr(miri, ignore)]
#[test]
fn runtime_descriptor_array_capability() {
    let source = r#"
        enable wgpu_binding_array;
        @group(0) @binding(0) var textures: binding_array<texture_2d<f32>>;

        @fragment
        fn main() -> @location(0) vec4<f32> {
            return textureLoad(textures[0], vec2<i32>(0), 0);
        }
    "#;

    let opts_unbounded = naga::back::spv::Options {
        lang_version: (1, 1),
        ..Default::default()
    };
    let (words_unbounded, caps_unbounded, _) = compile_spv(source, &opts_unbounded);
    assert!(caps_unbounded.contains(&Ca::RuntimeDescriptorArray));
    validate_spv_words(&words_unbounded, "vulkan1.1");

    let mut binding_map = naga::back::spv::BindingMap::new();
    binding_map.insert(
        naga::ResourceBinding {
            group: 0,
            binding: 0,
        },
        naga::back::spv::BindingInfo {
            descriptor_set: 0,
            binding: 0,
            binding_array_size: Some(4),
            ..Default::default()
        },
    );
    let opts_sized = naga::back::spv::Options {
        lang_version: (1, 1),
        binding_map,
        ..Default::default()
    };
    let (words_sized, caps_sized, _) = compile_spv(source, &opts_sized);
    assert!(!caps_sized.contains(&Ca::RuntimeDescriptorArray));
    validate_spv_words(&words_sized, "vulkan1.1");
}

#[cfg_attr(miri, ignore)]
#[test]
fn image_load_unsigned_bounds_checks_validate() {
    let source = r#"
        @group(0) @binding(0) var tex_1d: texture_1d<f32>;
        @group(0) @binding(1) var tex_2d_array: texture_2d_array<u32>;
        @group(0) @binding(2) var tex_3d: texture_3d<f32>;
        @group(0) @binding(3) var tex_ms: texture_multisampled_2d<f32>;
        @group(0) @binding(4) var tex_depth: texture_depth_2d;
        @group(0) @binding(5) var tex_storage: texture_storage_2d<r32float, read>;

        @fragment
        fn main() -> @location(0) vec4<f32> {
            let a = textureLoad(tex_1d, 0u, 0u);
            let b = vec4<f32>(textureLoad(tex_2d_array, vec2<u32>(0u), 0u, 0u));
            let c = textureLoad(tex_3d, vec3<u32>(0u), 0u);
            let d = textureLoad(tex_ms, vec2<u32>(0u), 0u);
            let e = textureLoad(tex_depth, vec2<u32>(0u), 0u);
            let f = textureLoad(tex_storage, vec2<u32>(0u));
            return a + b + c + d + vec4<f32>(e) + f;
        }
    "#;

    for policy in [
        naga::proc::BoundsCheckPolicy::Restrict,
        naga::proc::BoundsCheckPolicy::ReadZeroSkipWrite,
    ] {
        let opts = naga::back::spv::Options {
            lang_version: (1, 6),
            bounds_check_policies: naga::proc::BoundsCheckPolicies {
                image_load: policy,
                ..Default::default()
            },
            ..Default::default()
        };
        let (words, _, _) = compile_spv(source, &opts);
        validate_spv_words(&words, "vulkan1.3");
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn texture_num_layers_storage_and_sampled() {
    let source = r#"
        @group(0) @binding(0) var storage_arr: texture_storage_2d_array<rgba8unorm, write>;
        @group(0) @binding(1) var sampled_arr: texture_2d_array<f32>;
        @group(0) @binding(2) var depth_arr: texture_depth_2d_array;

        @compute @workgroup_size(1)
        fn main() {
            let _a = textureNumLayers(storage_arr);
            let _b = textureNumLayers(sampled_arr);
            let _c = textureNumLayers(depth_arr);
        }
    "#;

    let opts = naga::back::spv::Options {
        lang_version: (1, 6),
        ..Default::default()
    };
    let (words, _, dis) = compile_spv(source, &opts);
    assert_eq!(dis.matches("OpImageQuerySize ").count(), 1);
    assert_eq!(dis.matches("OpImageQuerySizeLod ").count(), 2);
    validate_spv_words(&words, "vulkan1.3");
}

#[cfg_attr(miri, ignore)]
#[test]
fn image_atomic_binding_array() {
    let source = r#"
        enable wgpu_binding_array;
        struct UniformIdx { idx: u32 }

        @group(0) @binding(0) var imgs: binding_array<texture_storage_2d<r32uint, atomic>, 4>;
        @group(0) @binding(1) var<uniform> u: UniformIdx;

        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            textureAtomicAdd(imgs[0], vec2<u32>(0u), 1u);
            textureAtomicAdd(imgs[u.idx], vec2<u32>(0u), 1u);
            textureAtomicAdd(imgs[gid.x], vec2<u32>(0u), 1u);
        }
    "#;

    let opts = naga::back::spv::Options {
        lang_version: (1, 6),
        ..Default::default()
    };
    let (words, caps, dis) = compile_spv(source, &opts);
    assert!(caps.contains(&Ca::StorageImageArrayDynamicIndexing));
    assert!(caps.contains(&Ca::StorageImageArrayNonUniformIndexing));
    assert!(caps.contains(&Ca::ShaderNonUniform));
    validate_spv_words(&words, "vulkan1.3");

    let non_uniform_ids: naga::FastHashSet<&str> = dis
        .lines()
        .filter_map(|line| {
            let rest = line.strip_prefix("OpDecorate ")?;
            rest.strip_suffix(" NonUniform")
        })
        .collect();
    let texel_ptr_ids: Vec<&str> = dis
        .lines()
        .filter(|line| line.contains("= OpImageTexelPointer "))
        .map(|line| line.split_whitespace().next().unwrap())
        .collect();
    assert_eq!(texel_ptr_ids.len(), 3);
    assert!(!non_uniform_ids.contains(texel_ptr_ids[0]));
    assert!(!non_uniform_ids.contains(texel_ptr_ids[1]));
    assert!(non_uniform_ids.contains(texel_ptr_ids[2]));
}
