use std::{
    borrow::Cow,
    hash::{DefaultHasher, Hash, Hasher},
};

use wgpu::{
    Backends, ColorTargetState, ColorWrites, Features, FragmentState, MultisampleState,
    PipelineLayoutDescriptor, RenderPipelineDescriptor, VertexState,
};
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
    TestingContext,
};
use wgpu_types::CreateShaderModuleDescriptorPassthrough;

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.push(METAL_PASSTHROUGH_SHADER);
    tests.push(METALLIB_PASSTHROUGH_SHADER);
    tests.push(HLSL_PASSTHROUGH_SHADER);
    tests.push(DXIL_PASSTHROUGH_SHADER);
    tests.push(SPIRV_PASSTHROUGH_SHADER);
    tests.push(GLSL_PASSTHROUGH_SHADER);
    tests.push(WGSL_PASSTHROUGH_SHADER);
    tests.push(ALL_PASSTHROUGH_SHADERS_BINARY);
    tests.push(ALL_PASSTHROUGH_SHADERS_SOURCE);
    tests.push(PASSTHROUGH_SHADERS_EXPLICIT_LAYOUT_VALIDATION);
    tests.push(PASSTHROUGH_DESCRIBED_COMPUTE);
    tests.push(PASSTHROUGH_DESCRIBED_RENDER);
    tests.push(PASSTHROUGH_DESCRIBED_CLIP_DISTANCES);
}

fn test_hash(ctx: &TestingContext, name: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    ctx.hash(&mut hasher);
    name.hash(&mut hasher);
    hasher.finish()
}

fn test_with_module(ctx: TestingContext, vertex: wgpu::ShaderModule, fragment: wgpu::ShaderModule) {
    let layout = ctx
        .device
        .create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[],
            immediate_size: 0,
        });
    let _pipeline = ctx
        .device
        .create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: Some(&layout),
            vertex: VertexState {
                module: &vertex,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: &fragment,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: ColorWrites::all(),
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
}

fn metal_source() -> Cow<'static, str> {
    Cow::Borrowed(include_str!("shader.metal"))
}

fn metal_test(ctx: TestingContext) {
    let module = unsafe {
        ctx.device
            .create_shader_module_passthrough(CreateShaderModuleDescriptorPassthrough {
                label: None,
                entry_points: Cow::Borrowed(&[
                    wgpu::PassthroughShaderEntryPoint {
                        name: "vs_main".into(),
                        workgroup_size: (0, 0, 0),
                        interface: None,
                        ..Default::default()
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: "fs_main".into(),
                        workgroup_size: (0, 0, 0),
                        interface: None,
                        ..Default::default()
                    },
                ]),
                msl: Some(metal_source()),
                ..Default::default()
            })
    };
    test_with_module(ctx, module.clone(), module);
}

#[apply(gpu_test!)]
static METAL_PASSTHROUGH_SHADER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::PASSTHROUGH_SHADERS)
            .skip(FailureCase::backend(!Backends::METAL)),
    )
    .run_sync(metal_test);

fn metallib_source(test_hash: u64) -> Cow<'static, [u8]> {
    struct FileDropGuard<'a> {
        file_name: &'a str,
    }
    impl Drop for FileDropGuard<'_> {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(self.file_name);
        }
    }
    if cfg!(not(target_vendor = "apple")) {
        return Cow::Borrowed(&[]);
    }
    let metal_compiler = std::process::Command::new("xcrun")
        .args(["--find", "metal"])
        .status()
        .is_ok_and(|a| a.success());
    let metallib_linker = std::process::Command::new("xcrun")
        .args(["--find", "metallib"])
        .status()
        .is_ok_and(|a| a.success());
    if !metal_compiler || !metallib_linker {
        panic!("Metal compiler or metallib linker not present. Most users can safely ignore this.");
    }
    let air_name = format!(
        "{}/tests/wgpu-gpu/passthrough/shader{test_hash}.air",
        env!("CARGO_MANIFEST_DIR")
    );
    let output_name = format!(
        "{}/tests/wgpu-gpu/passthrough/shader{test_hash}.metallib",
        env!("CARGO_MANIFEST_DIR")
    );

    let _air_drop_guard = FileDropGuard {
        file_name: &air_name,
    };

    {
        let output = std::process::Command::new("xcrun")
            .args([
                "metal",
                "-c",
                &format!(
                    "{}/tests/wgpu-gpu/passthrough/shader.metal",
                    env!("CARGO_MANIFEST_DIR")
                ),
                "-o",
                &air_name,
            ])
            .output()
            .unwrap();
        if !output.status.success() {
            panic!(
                "Failed to compile .metal into .air: {}",
                String::from_utf8(output.stderr).unwrap()
            );
        }
    }

    let _metallib_drop_guard = FileDropGuard {
        file_name: &output_name,
    };

    {
        let output = std::process::Command::new("xcrun")
            .args(["metallib", &air_name, "-o", &output_name])
            .output()
            .unwrap();
        if !output.status.success() {
            panic!(
                "Failed to compile .air into .metallib: {}",
                String::from_utf8(output.stderr).unwrap()
            );
        }
    }
    let source = std::fs::read(&output_name).unwrap();
    Cow::Owned(source)
}

fn metallib_test(ctx: TestingContext) {
    let test_hash = test_hash(&ctx, "metallib_test");
    let source = metallib_source(test_hash);
    let module = unsafe {
        ctx.device
            .create_shader_module_passthrough(CreateShaderModuleDescriptorPassthrough {
                label: None,
                entry_points: Cow::Borrowed(&[
                    wgpu::PassthroughShaderEntryPoint {
                        name: "vs_main".into(),
                        workgroup_size: (0, 0, 0),
                        interface: None,
                        ..Default::default()
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: "fs_main".into(),
                        workgroup_size: (0, 0, 0),
                        interface: None,
                        ..Default::default()
                    },
                ]),
                metallib: Some(std::borrow::Cow::Borrowed(&source)),
                ..Default::default()
            })
    };
    test_with_module(ctx, module.clone(), module);
}

#[apply(gpu_test!)]
static METALLIB_PASSTHROUGH_SHADER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::PASSTHROUGH_SHADERS)
            .skip(FailureCase::backend(!Backends::METAL)),
    )
    .run_sync(metallib_test);

fn hlsl_source() -> Cow<'static, str> {
    std::borrow::Cow::Borrowed(include_str!("shader.hlsl"))
}

fn hlsl_test(ctx: TestingContext) {
    let module = unsafe {
        ctx.device
            .create_shader_module_passthrough(CreateShaderModuleDescriptorPassthrough {
                entry_points: Cow::Borrowed(&[
                    wgpu::PassthroughShaderEntryPoint {
                        name: "vs_main".into(),
                        workgroup_size: (0, 0, 0),
                        interface: None,
                        ..Default::default()
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: "fs_main".into(),
                        workgroup_size: (0, 0, 0),
                        interface: None,
                        ..Default::default()
                    },
                ]),
                hlsl: Some(hlsl_source()),
                ..Default::default()
            })
    };
    test_with_module(ctx, module.clone(), module);
}

#[apply(gpu_test!)]
static HLSL_PASSTHROUGH_SHADER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::PASSTHROUGH_SHADERS)
            .skip(FailureCase::backend(!Backends::DX12)),
    )
    .run_sync(hlsl_test);

fn compile_dxil(entry: &str, stage_str: &str, test_hash: u64) -> Cow<'static, [u8]> {
    let out_path = format!(
        "{}/tests/wgpu-gpu/passthrough/shader{test_hash}.{stage_str}.cso",
        env!("CARGO_MANIFEST_DIR")
    );
    let cmd = std::process::Command::new("dxc")
        .args([
            "-T",
            &format!("{stage_str}_6_3"),
            "-E",
            entry,
            &format!(
                "{}/tests/wgpu-gpu/passthrough/shader.hlsl",
                env!("CARGO_MANIFEST_DIR")
            ),
            "-Fo",
            &out_path,
        ])
        .output()
        .unwrap_or_else(|e| {
            panic!("failed to run `dxc` (required to compile the passthrough test shaders; install the DirectX Shader Compiler and ensure `dxc` is on PATH): {e}")
        });
    let file = std::fs::read(&out_path);
    let _ = std::fs::remove_file(out_path);
    // Remove the file before checking for status
    if !cmd.status.success() {
        panic!("DXC failed:\n{}", String::from_utf8(cmd.stderr).unwrap());
    }
    let file = file.unwrap();
    Cow::Owned(file)
}

fn dxil_vertex_source(test_hash: u64) -> Cow<'static, [u8]> {
    if cfg!(target_os = "windows") {
        compile_dxil("vs_main", "vs", test_hash)
    } else {
        Cow::Borrowed(&[])
    }
}

fn dxil_fragment_source(test_hash: u64) -> Cow<'static, [u8]> {
    if cfg!(target_os = "windows") {
        compile_dxil("fs_main", "ps", test_hash)
    } else {
        Cow::Borrowed(&[])
    }
}

fn dxil_test(ctx: TestingContext) {
    let test_hash = test_hash(&ctx, "dxil_test");
    let vertex_source = dxil_vertex_source(test_hash);
    let vertex = unsafe {
        ctx.device
            .create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: None,
                entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
                    name: "vs_main".into(),
                    workgroup_size: (0, 0, 0),
                    interface: None,
                    ..Default::default()
                }]),
                dxil: Some(vertex_source),
                ..Default::default()
            })
    };
    let fragment_source = dxil_fragment_source(test_hash);
    let fragment = unsafe {
        ctx.device
            .create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: None,
                entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
                    name: "fs_main".into(),
                    workgroup_size: (0, 0, 0),
                    interface: None,
                    ..Default::default()
                }]),
                dxil: Some(fragment_source),
                ..Default::default()
            })
    };
    test_with_module(ctx, vertex, fragment);
}

#[apply(gpu_test!)]
static DXIL_PASSTHROUGH_SHADER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::PASSTHROUGH_SHADERS)
            .skip(FailureCase::backend(!Backends::DX12)),
    )
    .run_sync(dxil_test);

fn spirv_source(test_hash: u64) -> Cow<'static, [u32]> {
    let out_path = format!(
        "{}/tests/wgpu-gpu/passthrough/shader{test_hash}.spv",
        env!("CARGO_MANIFEST_DIR")
    );
    let cmd = std::process::Command::new("dxc")
        .args([
            "-spirv",
            "-T",
            "lib_6_3",
            "-fspv-target-env=vulkan1.0",
            // We need to tell it to compile for SPIRV which requires different info
            "-D",
            "SPIRV",
            &format!(
                "{}/tests/wgpu-gpu/passthrough/shader.hlsl",
                env!("CARGO_MANIFEST_DIR")
            ),
            "-Fo",
            &out_path,
        ])
        .output()
        .unwrap_or_else(|e| {
            panic!("failed to run `dxc` (required to compile the passthrough test shaders; install the DirectX Shader Compiler and ensure `dxc` is on PATH): {e}")
        });
    let file = std::fs::read(&out_path);
    let _ = std::fs::remove_file(out_path);
    // Remove the file before checking for status
    if !cmd.status.success() {
        panic!("DXC failed:\n{}", String::from_utf8(cmd.stderr).unwrap());
    }
    let file = file.unwrap();
    let spirv = bytemuck::pod_collect_to_vec::<u8, u32>(&file);
    Cow::Owned(spirv)
}

fn spirv_test(ctx: TestingContext) {
    let test_hash = test_hash(&ctx, "spirv_test");
    let module = unsafe {
        ctx.device
            .create_shader_module_passthrough(CreateShaderModuleDescriptorPassthrough {
                entry_points: Cow::Borrowed(&[
                    wgpu::PassthroughShaderEntryPoint {
                        name: "vs_main".into(),
                        workgroup_size: (0, 0, 0),
                        interface: None,
                        ..Default::default()
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: "fs_main".into(),
                        workgroup_size: (0, 0, 0),
                        interface: None,
                        ..Default::default()
                    },
                ]),
                spirv: Some(spirv_source(test_hash)),
                ..Default::default()
            })
    };
    test_with_module(ctx, module.clone(), module);
}

#[apply(gpu_test!)]
static SPIRV_PASSTHROUGH_SHADER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::PASSTHROUGH_SHADERS)
            .skip(FailureCase::backend(!Backends::VULKAN)),
    )
    .run_sync(spirv_test);

fn is_gles(ctx: &TestingContext) -> bool {
    unsafe {
        let Some(dev) = ctx.adapter.as_hal::<wgpu::hal::gles::Api>() else {
            return false;
        };
        let version = dev.get_glsl_version();
        matches!(version, naga::back::glsl::Version::Embedded { .. })
    }
}

fn glsl_vertex_source(ctx: &TestingContext) -> Cow<'static, str> {
    let version_string = if is_gles(ctx) {
        "#version 300 es\nprecision highp float;\n"
    } else {
        "#version 330 core\n"
    };
    std::borrow::Cow::Owned(format!("{version_string}{}", include_str!("shader.vert")))
}

fn glsl_fragment_source(ctx: &TestingContext) -> Cow<'static, str> {
    let version_string = if is_gles(ctx) {
        "#version 300 es\nprecision highp float;\n"
    } else {
        "#version 330 core\n"
    };
    std::borrow::Cow::Owned(format!("{version_string}{}", include_str!("shader.frag")))
}

fn glsl_test(ctx: TestingContext) {
    let vertex = unsafe {
        ctx.device
            .create_shader_module_passthrough(CreateShaderModuleDescriptorPassthrough {
                entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
                    name: "vs_main".into(),
                    workgroup_size: (0, 0, 0),
                    interface: None,
                    ..Default::default()
                }]),
                glsl: Some(glsl_vertex_source(&ctx)),
                ..Default::default()
            })
    };
    let fragment = unsafe {
        ctx.device
            .create_shader_module_passthrough(CreateShaderModuleDescriptorPassthrough {
                entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
                    name: "fs_main".into(),
                    workgroup_size: (0, 0, 0),
                    interface: None,
                    ..Default::default()
                }]),
                glsl: Some(glsl_fragment_source(&ctx)),
                ..Default::default()
            })
    };
    test_with_module(ctx, vertex, fragment);
}

#[apply(gpu_test!)]
static GLSL_PASSTHROUGH_SHADER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::PASSTHROUGH_SHADERS)
            .skip(FailureCase::backend(!Backends::GL)),
    )
    .run_sync(glsl_test);

fn wgsl_source() -> Cow<'static, str> {
    std::borrow::Cow::Borrowed(include_str!("shader.wgsl"))
}

fn wgsl_test(ctx: TestingContext) {
    let module = unsafe {
        ctx.device
            .create_shader_module_passthrough(CreateShaderModuleDescriptorPassthrough {
                wgsl: Some(wgsl_source()),
                ..Default::default()
            })
    };
    test_with_module(ctx, module.clone(), module);
}

#[apply(gpu_test!)]
static WGSL_PASSTHROUGH_SHADER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::PASSTHROUGH_SHADERS)
            .skip(FailureCase::backend(!Backends::BROWSER_WEBGPU)),
    )
    .run_sync(wgsl_test);

fn all_passthrough_shaders_binary(ctx: TestingContext) {
    #[allow(unused_variables)]
    let test_hash = test_hash(&ctx, "all_passthrough_binary");
    let desc = CreateShaderModuleDescriptorPassthrough {
        entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
            name: "vs_main".into(),
            workgroup_size: (0, 0, 0),
            interface: None,
            ..Default::default()
        }]),
        #[cfg(not(target_arch = "wasm32"))]
        spirv: Some(spirv_source(test_hash)),
        #[cfg(not(target_arch = "wasm32"))]
        dxil: Some(dxil_vertex_source(test_hash)),
        #[cfg(not(target_arch = "wasm32"))]
        metallib: Some(metallib_source(test_hash)),
        glsl: Some(glsl_vertex_source(&ctx)),
        wgsl: Some(wgsl_source()),
        ..Default::default()
    };
    let vertex = unsafe { ctx.device.create_shader_module_passthrough(desc.clone()) };
    let desc = CreateShaderModuleDescriptorPassthrough {
        entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
            name: "fs_main".into(),
            workgroup_size: (0, 0, 0),
            interface: None,
            ..Default::default()
        }]),
        #[cfg(not(target_arch = "wasm32"))]
        dxil: Some(dxil_fragment_source(test_hash)),
        glsl: Some(glsl_fragment_source(&ctx)),
        ..desc
    };
    let fragment = unsafe { ctx.device.create_shader_module_passthrough(desc) };
    test_with_module(ctx, vertex, fragment);
}

#[apply(gpu_test!)]
static ALL_PASSTHROUGH_SHADERS_BINARY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().features(Features::PASSTHROUGH_SHADERS))
    .run_sync(all_passthrough_shaders_binary);

fn all_passthrough_shader_source(ctx: TestingContext) {
    #[allow(unused_variables)]
    let test_hash = test_hash(&ctx, "all_passthrough_source");
    let desc = CreateShaderModuleDescriptorPassthrough {
        entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
            name: "vs_main".into(),
            workgroup_size: (0, 0, 0),
            interface: None,
            ..Default::default()
        }]),
        #[cfg(not(target_arch = "wasm32"))]
        spirv: Some(spirv_source(test_hash)),
        hlsl: Some(hlsl_source()),
        msl: Some(metal_source()),
        glsl: Some(glsl_vertex_source(&ctx)),
        wgsl: Some(wgsl_source()),
        ..Default::default()
    };
    let vertex = unsafe { ctx.device.create_shader_module_passthrough(desc.clone()) };
    let desc = CreateShaderModuleDescriptorPassthrough {
        entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
            name: "fs_main".into(),
            workgroup_size: (0, 0, 0),
            interface: None,
            ..Default::default()
        }]),
        glsl: Some(glsl_fragment_source(&ctx)),
        ..desc
    };
    let fragment = unsafe { ctx.device.create_shader_module_passthrough(desc) };
    test_with_module(ctx, vertex, fragment);
}

#[apply(gpu_test!)]
static ALL_PASSTHROUGH_SHADERS_SOURCE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().features(Features::PASSTHROUGH_SHADERS))
    .run_sync(all_passthrough_shader_source);

fn explicit_layout_validation(ctx: TestingContext) {
    #[allow(unused_variables)]
    let test_hash = test_hash(&ctx, "explicit_layout_validation");
    let desc = CreateShaderModuleDescriptorPassthrough {
        entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
            name: "vs_main".into(),
            workgroup_size: (0, 0, 0),
            interface: None,
            ..Default::default()
        }]),
        #[cfg(not(target_arch = "wasm32"))]
        spirv: Some(spirv_source(test_hash)),
        hlsl: Some(hlsl_source()),
        msl: Some(metal_source()),
        glsl: Some(glsl_vertex_source(&ctx)),
        wgsl: Some(wgsl_source()),
        ..Default::default()
    };
    let vertex = unsafe { ctx.device.create_shader_module_passthrough(desc.clone()) };
    let desc = CreateShaderModuleDescriptorPassthrough {
        entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
            name: "fs_main".into(),
            workgroup_size: (0, 0, 0),
            interface: None,
            ..Default::default()
        }]),
        glsl: Some(glsl_fragment_source(&ctx)),
        ..desc
    };
    let fragment = unsafe { ctx.device.create_shader_module_passthrough(desc) };

    let _pipeline = ctx
        .device
        .create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: VertexState {
                module: &vertex,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: &fragment,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: ColorWrites::all(),
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
}

#[apply(gpu_test!)]
static PASSTHROUGH_SHADERS_EXPLICIT_LAYOUT_VALIDATION: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            TestParameters::default()
                .features(Features::PASSTHROUGH_SHADERS)
                .expect_fail(FailureCase::always()),
        )
        .run_sync(explicit_layout_validation);

/// Compiles `entry_point` of `wgsl` for `layout` and `vertex_buffers` the way a custom shader
/// compiler would: with naga, configured only by the options `Device::passthrough_binding_options`
/// returns for them. The returned entry point has what Metal and GL need, from naga's reflection,
/// but no interface description.
fn compile(
    ctx: &TestingContext,
    layout: &wgpu::PipelineLayout,
    vertex_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    wgsl: &str,
    stage: naga::ShaderStage,
    entry_point: &str,
) -> (
    wgpu::ShaderModuleDescriptorPassthrough<'static>,
    wgpu::PassthroughShaderEntryPoint<'static>,
) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    let (module, info) = naga::back::pipeline_constants::process_overrides(
        &module,
        &info,
        Some((stage, entry_point)),
        &Default::default(),
    )
    .unwrap();
    let ep_info = info.get_entry_point(0);
    let binding_of = |handle: naga::Handle<naga::GlobalVariable>| {
        module.global_variables[handle].binding.unwrap()
    };
    let [x, y, z] = module.entry_points[0].workgroup_size;
    let mut desc = CreateShaderModuleDescriptorPassthrough::default();
    let mut ep = wgpu::PassthroughShaderEntryPoint {
        name: entry_point.to_string().into(),
        workgroup_size: (x, y, z),
        texture_sampler_pairs: ep_info
            .sampling_set
            .iter()
            .map(|key| (binding_of(key.image), binding_of(key.sampler)))
            .collect(),
        ..Default::default()
    };

    match ctx
        .device
        .passthrough_binding_options(layout, vertex_buffers)
        .unwrap()
    {
        #[cfg(any(
            target_os = "windows",
            target_os = "linux",
            target_os = "android",
            target_os = "freebsd",
            target_os = "macos"
        ))]
        wgpu::hal::NagaBindingOptions::SpirV(options) => {
            let pipeline_options = naga::back::spv::PipelineOptions {
                shader_stage: stage,
                entry_point: entry_point.to_string(),
            };
            let spirv =
                naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline_options))
                    .unwrap();
            desc.spirv = Some(Cow::Owned(spirv));
        }
        #[cfg(target_vendor = "apple")]
        wgpu::hal::NagaBindingOptions::Msl {
            mut options,
            vertex_buffer_mappings,
            vertex,
            fragment,
            compute,
            ..
        } => {
            let resources = match stage {
                naga::ShaderStage::Vertex => vertex,
                naga::ShaderStage::Fragment => fragment,
                naga::ShaderStage::Compute => compute,
                _ => unreachable!(),
            };
            options
                .per_entry_point_map
                .insert(entry_point.to_string(), resources);
            let pipeline_options = naga::back::msl::PipelineOptions {
                entry_point: Some((stage, entry_point.to_string())),
                vertex_pulling_transform: stage == naga::ShaderStage::Vertex,
                vertex_buffer_mappings,
                ..Default::default()
            };
            let (msl, translation) =
                naga::back::msl::write_string(&module, &info, &options, &pipeline_options).unwrap();
            ep.name = translation.entry_point_names[0].clone().unwrap().into();
            let mut metal = wgpu::PassthroughMetalInfo::default();
            let mut sized_buffers = Vec::new();
            let mut threadgroup_memory_lengths = Vec::new();
            for (handle, var) in module.global_variables.iter() {
                let inner = &module.types[var.ty].inner;
                if var.space == naga::AddressSpace::WorkGroup && !ep_info[handle].is_empty() {
                    threadgroup_memory_lengths.push(inner.size(module.to_ctx()));
                }
                if inner.needs_host_buffer_byte_size(&module.types) {
                    sized_buffers.push(binding_of(handle));
                }
            }
            metal.sized_buffers = sized_buffers.into();
            metal.threadgroup_memory_lengths = threadgroup_memory_lengths.into();
            metal.vertex_buffers = vertex_buffers
                .iter()
                .map(|vb| {
                    vb.as_ref()
                        .map(|vb| wgpu::PassthroughVertexBufferLayout {
                            array_stride: vb.array_stride,
                            step_mode: vb.step_mode,
                            attributes: vb.attributes.to_vec(),
                        })
                        .unwrap_or_default()
                })
                .collect();
            ep.metal = metal;
            desc.msl = Some(Cow::Owned(msl));
        }
        #[cfg(target_os = "windows")]
        wgpu::hal::NagaBindingOptions::Hlsl(options) => {
            let pipeline_options = naga::back::hlsl::PipelineOptions {
                entry_point: Some((stage, entry_point.to_string())),
                multisampled: false,
            };
            let mut hlsl = String::new();
            let reflection = naga::back::hlsl::Writer::new(&mut hlsl, &options, &pipeline_options)
                .write(&module, &info, None)
                .unwrap();
            ep.name = reflection.entry_point_names[0].clone().unwrap().into();
            desc.hlsl = Some(Cow::Owned(hlsl));
        }
        wgpu::hal::NagaBindingOptions::Glsl {
            options,
            bounds_check_policies,
        } => {
            let pipeline_options = naga::back::glsl::PipelineOptions {
                shader_stage: stage,
                entry_point: entry_point.to_string(),
                multiview: None,
            };
            let mut glsl = String::new();
            let reflection = naga::back::glsl::Writer::new(
                &mut glsl,
                &options,
                &pipeline_options,
                bounds_check_policies,
            )
            .write(&module, &info)
            .unwrap();
            let uniforms = reflection
                .uniforms
                .iter()
                .map(|(&handle, name)| (name.clone(), binding_of(handle)));
            let textures = reflection
                .texture_mapping
                .iter()
                .map(|(name, mapping)| (name.clone(), binding_of(mapping.texture)));
            ep.gl = wgpu::PassthroughGlInfo {
                resource_names: uniforms.chain(textures).collect(),
                immediates: reflection
                    .immediates_items
                    .iter()
                    .map(|item| wgpu::PassthroughGlImmediate {
                        name: item.access_path.clone(),
                        ty: item.ty,
                        offset: item.offset,
                    })
                    .collect(),
            };
            desc.glsl = Some(Cow::Owned(glsl));
        }
        other => panic!("unexpected binding options {other:?}"),
    }
    (desc, ep)
}

/// Creates a passthrough module with one described entry point, compiled for `layout`, which
/// `module_layout` describes, and for `vertex_buffers`.
fn described_module(
    ctx: &TestingContext,
    (layout, module_layout): (
        &wgpu::PipelineLayout,
        &wgpu::PassthroughPipelineLayout<'static>,
    ),
    vertex_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    wgsl: &str,
    stage: naga::ShaderStage,
    entry_point: &str,
    describe: impl FnOnce(&mut wgpu::PassthroughShaderEntryPoint<'static>),
) -> (wgpu::ShaderModule, String) {
    let (desc, mut ep) = compile(ctx, layout, vertex_buffers, wgsl, stage, entry_point);
    describe(&mut ep);
    let name = ep.name.to_string();
    let module = unsafe {
        ctx.device
            .create_shader_module_passthrough(CreateShaderModuleDescriptorPassthrough {
                entry_points: Cow::Owned(vec![ep]),
                layout: Some(module_layout.clone()),
                ..desc
            })
    };
    (module, name)
}

/// Creates the bind group layouts of `module_layout` and a pipeline layout using them.
fn pipeline_layout(
    ctx: &TestingContext,
    module_layout: &wgpu::PassthroughPipelineLayout<'static>,
) -> (Vec<wgpu::BindGroupLayout>, wgpu::PipelineLayout) {
    let bgls = module_layout
        .bind_group_layouts
        .iter()
        .map(|entries| {
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries,
                })
        })
        .collect::<Vec<_>>();
    let layout = ctx
        .device
        .create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &bgls.iter().map(Some).collect::<Vec<_>>(),
            immediate_size: module_layout.immediate_size,
        });
    (bgls, layout)
}

fn read_back(ctx: &TestingContext, buffer: &wgpu::Buffer, len: usize) -> Vec<u8> {
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| ());
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let data = buffer.slice(..).get_mapped_range().unwrap()[..len].to_vec();
    data
}

const DESCRIBED_COMPUTE_WGSL: &str = "
@group(0) @binding(3) var<storage, read> input: array<u32>;
@group(1) @binding(1) var<uniform> params: vec4<u32>;
@group(1) @binding(6) var<storage, read_write> output: array<u32>;
var<immediate> factors: vec2<u32>;
var<workgroup> scratch: array<u32, 4>;

@compute @workgroup_size(4)
fn cs_main(@builtin(local_invocation_index) index: u32) {
    scratch[index] = input[index] * params.y;
    workgroupBarrier();
    if index == 0u {
        output[0] = arrayLength(&input);
        output[1] = arrayLength(&output);
        output[2] = scratch[0] + scratch[1] + scratch[2] + scratch[3];
        output[3] = factors.x * factors.y;
    }
}
";

/// Runs a compute shader with sparse bindings in two groups, a uniform buffer, storage buffers
/// whose sizes it reads, immediate data and workgroup memory.
fn described_compute_test(ctx: TestingContext) {
    let compute = wgpu::ShaderStages::COMPUTE;
    let buffer_entry = |binding, ty, min_binding_size| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: compute,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(min_binding_size),
        },
        count: None,
    };
    let input_entry = buffer_entry(3, wgpu::BufferBindingType::Storage { read_only: true }, 4);
    let params_entry = buffer_entry(1, wgpu::BufferBindingType::Uniform, 16);
    let output_entry = buffer_entry(6, wgpu::BufferBindingType::Storage { read_only: false }, 4);
    let module_layout = wgpu::PassthroughPipelineLayout {
        bind_group_layouts: Cow::Owned(vec![
            Cow::Owned(vec![input_entry]),
            Cow::Owned(vec![params_entry, output_entry]),
        ]),
        immediate_size: 8,
    };
    let (bgls, layout) = pipeline_layout(&ctx, &module_layout);
    let described = |entry: &wgpu::BindGroupLayoutEntry, group| wgpu::PassthroughBinding {
        binding: wgpu::ResourceBinding {
            group,
            binding: entry.binding,
        },
        ty: entry.ty,
    };
    let bindings = vec![
        described(&input_entry, 0),
        described(&params_entry, 1),
        described(&output_entry, 1),
    ];
    let (module, entry_point) = described_module(
        &ctx,
        (&layout, &module_layout),
        &[],
        DESCRIBED_COMPUTE_WGSL,
        naga::ShaderStage::Compute,
        "cs_main",
        |ep| {
            ep.interface = Some(wgpu::PassthroughEntryPointInterfaceInfo {
                bindings: Cow::Owned(bindings),
                total_workgroup_memory: 16,
                immediate_data_size: 8,
                immediate_data_ranges: core::iter::once(0..8).collect(),
                inputs: Cow::Owned(vec![wgpu::PassthroughVarying::BuiltIn(
                    wgpu::BuiltIn::LocalInvocationIndex,
                )]),
                ..empty_interface(wgpu::ShaderStage::Compute)
            });
        },
    );
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module: &module,
            entry_point: Some(&entry_point),
            compilation_options: Default::default(),
            cache: None,
        });

    let buffer = |contents: &[u32], size, usage| {
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(contents));
        buffer
    };
    let input = buffer(&[1, 2, 3, 4, 5], 20, wgpu::BufferUsages::STORAGE);
    let params = buffer(&[0, 10, 0, 0], 16, wgpu::BufferUsages::UNIFORM);
    let output = buffer(
        &[],
        16,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let readback = buffer(&[], 16, wgpu::BufferUsages::MAP_READ);
    let bind_group = |layout, entries: &[(u32, &wgpu::Buffer)]| {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout,
            entries: &entries
                .iter()
                .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        })
    };
    let group_0 = bind_group(&bgls[0], &[(3, &input)]);
    let group_1 = bind_group(&bgls[1], &[(1, &params), (6, &output)]);

    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group_0, &[]);
        pass.set_bind_group(1, &group_1, &[]);
        pass.set_immediates(0, bytemuck::cast_slice(&[6u32, 7]));
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 16);
    ctx.queue.submit(Some(encoder.finish()));

    assert_eq!(
        read_back(&ctx, &readback, 16),
        bytemuck::cast_slice::<u32, u8>(&[5, 4, 100, 42])
    );
}

#[apply(gpu_test!)]
static PASSTHROUGH_DESCRIBED_COMPUTE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::PASSTHROUGH_SHADERS | Features::IMMEDIATES)
            .downlevel_flags(wgpu::DownlevelFlags::COMPUTE_SHADERS)
            .limits(wgpu::Limits {
                max_immediate_size: 8,
                ..wgpu::Limits::downlevel_defaults()
            })
            // https://github.com/gfx-rs/wgpu/issues/9184
            .expect_fail(
                FailureCase::molten_vk()
                    .validation_error("Shader library compile failed")
                    .validation_error("could not be compiled into pipeline")
                    .unexpected_error("Unexpected Vulkan error: ERROR_INITIALIZATION_FAILED"),
            ),
    )
    .run_sync(described_compute_test);

fn described_render_wgsl(clip: bool) -> String {
    let (enable, member, statement) = if clip {
        (
            "enable clip_distances;",
            "@builtin(clip_distances) clip: array<f32, 1>,",
            "out.clip[0] = position.x;",
        )
    } else {
        ("", "", "")
    };
    format!(
        "{enable}
struct VertexOutput {{
    @builtin(position) position: vec4f,
    {member}
}}

@vertex
fn vs_main(@location(0) position: vec2f) -> VertexOutput {{
    var out: VertexOutput;
    out.position = vec4f(position, 0.0, 1.0);
    {statement}
    return out;
}}

@group(0) @binding(2) var tex: texture_2d<f32>;
@group(0) @binding(5) var samp: sampler;

@fragment
fn fs_main() -> @location(0) vec4f {{
    return textureSample(tex, samp, vec2f(1.75, 0.5));
}}
"
    )
}

/// Draws to a 2x1 target from a vertex buffer, sampling a red and green texture with a mirroring
/// sampler that gives red. The texture and sampler use sparse bindings, and the pipeline derives
/// its layout. With `clip`, the clip distance is the x coordinate, so only the right pixel is
/// drawn.
fn described_render_test(ctx: TestingContext, clip: bool) {
    let fragment_stage = wgpu::ShaderStages::FRAGMENT;
    let texture_entry = wgpu::BindGroupLayoutEntry {
        binding: 2,
        visibility: fragment_stage,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let sampler_entry = wgpu::BindGroupLayoutEntry {
        binding: 5,
        visibility: fragment_stage,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    };
    // The layout the pipeline derives.
    let module_layout = wgpu::PassthroughPipelineLayout {
        bind_group_layouts: Cow::Owned(vec![Cow::Owned(vec![texture_entry, sampler_entry])]),
        immediate_size: 0,
    };
    let (_, layout) = pipeline_layout(&ctx, &module_layout);
    let wgsl = described_render_wgsl(clip);

    let position = wgpu::PassthroughVarying::BuiltIn(wgpu::BuiltIn::Position { invariant: false });
    let mut vertex_outputs = vec![position];
    if clip {
        vertex_outputs.push(wgpu::PassthroughVarying::BuiltIn(
            wgpu::BuiltIn::ClipDistances,
        ));
    }
    let vertex_buffers = [Some(wgpu::VertexBufferLayout {
        array_stride: 8,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![0 => Float32x2],
    })];
    let (vertex, vs) = described_module(
        &ctx,
        (&layout, &module_layout),
        &vertex_buffers,
        &wgsl,
        naga::ShaderStage::Vertex,
        "vs_main",
        |ep| {
            ep.clip_distance_count = u32::from(clip);
            ep.interface = Some(wgpu::PassthroughEntryPointInterfaceInfo {
                inputs: Cow::Owned(vec![wgpu::PassthroughVarying::UserDefined {
                    location: 0,
                    ty: wgpu::PassthroughVaryingType {
                        scalar: wgpu::PassthroughScalarType::F32,
                        components: 2,
                    },
                    interpolation: None,
                    sampling: None,
                    per_primitive: false,
                    blend_src: None,
                }]),
                outputs: Cow::Owned(vertex_outputs),
                ..empty_interface(wgpu::ShaderStage::Vertex)
            });
        },
    );
    let binding = |binding| wgpu::ResourceBinding { group: 0, binding };
    let (fragment, fs) = described_module(
        &ctx,
        (&layout, &module_layout),
        &[],
        &wgsl,
        naga::ShaderStage::Fragment,
        "fs_main",
        |ep| {
            ep.interface = Some(wgpu::PassthroughEntryPointInterfaceInfo {
                bindings: Cow::Owned(vec![
                    wgpu::PassthroughBinding {
                        binding: binding(2),
                        ty: texture_entry.ty,
                    },
                    wgpu::PassthroughBinding {
                        binding: binding(5),
                        ty: sampler_entry.ty,
                    },
                ]),
                outputs: Cow::Owned(vec![wgpu::PassthroughVarying::UserDefined {
                    location: 0,
                    ty: wgpu::PassthroughVaryingType {
                        scalar: wgpu::PassthroughScalarType::F32,
                        components: 4,
                    },
                    interpolation: None,
                    sampling: None,
                    per_primitive: false,
                    blend_src: None,
                }]),
                ..empty_interface(wgpu::ShaderStage::Fragment)
            });
        },
    );
    let pipeline = ctx
        .device
        .create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: VertexState {
                module: &vertex,
                entry_point: Some(&vs),
                compilation_options: Default::default(),
                buffers: &vertex_buffers,
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: &fragment,
                entry_point: Some(&fs),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: ColorWrites::all(),
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

    let vertices = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 24,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue.write_buffer(
        &vertices,
        0,
        bytemuck::cast_slice(&[-1.0f32, -1.0, 3.0, -1.0, -1.0, 3.0]),
    );
    let size = wgpu::Extent3d {
        width: 2,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = |usage| {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let sampled = texture(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
    ctx.queue.write_texture(
        sampled.as_image_copy(),
        &[255, 0, 0, 255, 0, 255, 0, 255],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: None,
        },
        size,
    );
    let sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::MirrorRepeat,
        ..Default::default()
    });
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(
                    &sampled.create_view(&Default::default()),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });

    let target = texture(wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
    let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.create_view(&Default::default()),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        size,
    );
    ctx.queue.submit(Some(encoder.finish()));

    let left: [u8; 4] = if clip {
        [0, 0, 255, 255]
    } else {
        [255, 0, 0, 255]
    };
    assert_eq!(
        read_back(&ctx, &readback, 8),
        [left, [255, 0, 0, 255]].concat()
    );
}

#[apply(gpu_test!)]
static PASSTHROUGH_DESCRIBED_RENDER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().features(Features::PASSTHROUGH_SHADERS))
    .run_sync(|ctx| described_render_test(ctx, false));

#[apply(gpu_test!)]
static PASSTHROUGH_DESCRIBED_CLIP_DISTANCES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::PASSTHROUGH_SHADERS | Features::CLIP_DISTANCES)
            // https://github.com/gfx-rs/wgpu/issues/9184
            .expect_fail(
                FailureCase::molten_vk()
                    .validation_error("Shader library compile failed")
                    .validation_error("could not be compiled into pipeline")
                    .unexpected_error("Unexpected Vulkan error: ERROR_INITIALIZATION_FAILED"),
            ),
    )
    .run_sync(|ctx| described_render_test(ctx, true));

fn empty_interface(stage: wgpu::ShaderStage) -> wgpu::PassthroughEntryPointInterfaceInfo<'static> {
    wgpu::PassthroughEntryPointInterfaceInfo {
        stage,
        bindings: Cow::Borrowed(&[]),
        total_workgroup_memory: 0,
        immediate_data_size: 0,
        immediate_data_ranges: Cow::Borrowed(&[]),
        inputs: Cow::Borrowed(&[]),
        outputs: Cow::Borrowed(&[]),
        used_features: wgpu::Features::empty(),
    }
}
