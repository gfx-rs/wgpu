use std::{borrow::Cow, num::NonZeroU64};

use wgpu::util::DeviceExt;
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
    TestingContext,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.extend([
        WORKGROUP_MIXED_LAYOUTS,
        WORKGROUP_MIXED_LAYOUTS_SPIRV_PASSTHROUGH,
        WORKGROUP_MIXED_LAYOUTS_SPIRV_ROUNDTRIP,
        WORKGROUP_ATOMIC_ARRAY_LAYOUTS,
    ]);
}

fn wgsl_parameters() -> TestParameters {
    TestParameters::default().test_features_limits()
}

fn vulkan_parameters() -> TestParameters {
    wgsl_parameters().skip(FailureCase::backend(!wgpu::Backends::VULKAN))
}

// https://github.com/gfx-rs/wgpu/issues/9184
fn molten_vk_workgroup_init_failure() -> FailureCase {
    FailureCase::molten_vk()
        .validation_error("Shader library compile failed")
        .validation_error("could not be compiled into pipeline")
        .unexpected_error("Unexpected Vulkan error: ERROR_INITIALIZATION_FAILED")
}

const MIXED_LAYOUT_SHADER: &str = r#"
struct Badge {
    @align(32) @size(16) tag: u32,
    @align(16) @size(16) pair: vec2<u32>,
}

struct Record {
    @align(32) @size(16) header: u32,
    values: array<vec3<u32>, 2>,
    @align(32) footer: vec2<u32>,
    @align(32) badge: Badge,
}

const INIT_BADGE: Badge = Badge(23u, vec2<u32>(29u, 31u));

const INIT_RECORD: Record = Record(
    19u,
    array<vec3<u32>, 2>(vec3<u32>(2u, 3u, 4u), vec3<u32>(5u, 6u, 7u)),
    vec2<u32>(11u, 13u),
    INIT_BADGE,
);

@group(0) @binding(0) var<storage, read> source_data: array<Record, 8>;
@group(0) @binding(1) var<storage, read_write> result_data: array<Record, 8>;
@group(0) @binding(2) var<uniform> uniform_data: array<Record, 8>;
var<workgroup> scratch_data: array<Record, 8>;
var<workgroup> scratch_uniform: array<Record, 8>;
var<workgroup> scratch_badge: array<Badge, 8>;
var<private> private_data: Record;
var<private> init_private: Record = INIT_RECORD;
var<private> private_badge: Badge;
var<private> init_private_badge: Badge = INIT_BADGE;

fn copy_array_fn(src: ptr<function, array<Record, 8>>, dst: ptr<function, array<Record, 8>>) {
    *dst = *src;
}

fn copy_private_record(src: ptr<function, Record>, dst: ptr<private, Record>) {
    *dst = *src;
}

fn copy_private_badge(src: ptr<function, Badge>, dst: ptr<private, Badge>) {
    *dst = *src;
}

fn adjust_workgroup(index: u32) {
    scratch_data[index].header += 100u + index;
}

fn adjust_function(value: ptr<function, Record>) {
    (*value).footer.x += 7u;
}

@compute @workgroup_size(8)
fn main(@builtin(local_invocation_index) lane: u32) {
    let zero_check =
        scratch_data[lane].header + scratch_uniform[lane].footer.y + scratch_badge[lane].tag;
    workgroupBarrier();
    if lane == 0u {
        var src_array = source_data;
        var dst_array: array<Record, 8>;
        copy_array_fn(&src_array, &dst_array);
        scratch_data = dst_array;
        scratch_uniform = uniform_data;
        for (var i = 0u; i < 8u; i += 1u) {
            scratch_badge[i] = source_data[i].badge;
        }
    }
    workgroupBarrier();

    var local_value = scratch_data[lane];
    copy_private_record(&local_value, &private_data);
    local_value = private_data;
    scratch_data[lane] = local_value;
    adjust_workgroup(lane);

    var local_badge = scratch_badge[lane];
    copy_private_badge(&local_badge, &private_badge);
    local_badge = private_badge;
    local_badge.tag += 50u + lane;
    scratch_badge[lane] = local_badge;
    workgroupBarrier();

    let next_lane = (lane + 1u) % 8u;
    var copied = scratch_data[next_lane];
    var local_init: Record = INIT_RECORD;
    var local_init_badge: Badge = INIT_BADGE;
    adjust_function(&copied);
    copied.header +=
        zero_check + scratch_uniform[lane].header + init_private.header + local_init.header;
    copied.values[0] += scratch_uniform[lane].values[0] + init_private.values[0];
    copied.values[1] ^= scratch_uniform[lane].values[1] ^ local_init.values[1];
    copied.footer.x += init_private.footer.x;
    copied.footer.y += scratch_uniform[lane].footer.y + local_init.footer.y;

    var out_badge = scratch_badge[next_lane];
    out_badge.tag += uniform_data[lane].badge.tag + init_private_badge.tag + local_init_badge.tag;
    out_badge.pair += uniform_data[lane].badge.pair + init_private_badge.pair + local_init_badge.pair;
    copied.badge = out_badge;
    result_data[lane] = copied;
    out_badge.tag += 3u;
    result_data[lane].badge = out_badge;
}
"#;

const RECORD_WORDS: usize = 32;
const RECORD_FIELDS: [usize; 12] = [0, 4, 5, 6, 8, 9, 10, 16, 17, 24, 28, 29];
const SENTINEL: u32 = 0xdead_beef;

fn records(bias: u32) -> Vec<[u32; RECORD_WORDS]> {
    let mut values = vec![[0xbaad_f00d; RECORD_WORDS]; 8];
    for (index, record) in values.iter_mut().enumerate() {
        for (field, &offset) in RECORD_FIELDS.iter().enumerate() {
            record[offset] = bias + index as u32 * 100 + field as u32 + 1;
        }
    }
    values
}

#[apply(gpu_test!)]
static WORKGROUP_MIXED_LAYOUTS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        // `glsl-out` does not synthesize struct padding fields for custom `@align`/`@size`.
        wgsl_parameters()
            .skip(FailureCase::backend(wgpu::Backends::GL))
            .expect_fail(molten_vk_workgroup_init_failure()),
    )
    .run_async(|ctx| async move { run_mixed_layouts(&ctx, ShaderInput::Wgsl).await });

#[apply(gpu_test!)]
static WORKGROUP_MIXED_LAYOUTS_SPIRV_PASSTHROUGH: GpuTestConfiguration =
    GpuTestConfiguration::new()
        // `compile_mixed_layout_spirv` keeps `zero_initialize_workgroup_memory` at its
        // `Polyfill` default (rather than `Native` `OpConstantNull` on `Workgroup`), so
        // `#9184` does not apply here.
        .parameters(vulkan_parameters().features(wgpu::Features::PASSTHROUGH_SHADERS))
        .run_async(|ctx| async move {
            run_mixed_layouts(&ctx, ShaderInput::PassthroughSpirv((1, 0))).await;
            // Vulkan 1.2+ guarantees native SPIR-V 1.4 and 1.5 support, exercising both
            // the 1.4 hybrid profile (`Workgroup` implicit + `Private`/`Function` explicit +
            // `OpCopyLogical`) and the 1.5 all-implicit profile directly in the Vulkan driver.
            if adapter_supports_vulkan_1_2(&ctx) {
                run_mixed_layouts(&ctx, ShaderInput::PassthroughSpirv((1, 4))).await;
                run_mixed_layouts(&ctx, ShaderInput::PassthroughSpirv((1, 5))).await;
            }
        });

#[apply(gpu_test!)]
static WORKGROUP_MIXED_LAYOUTS_SPIRV_ROUNDTRIP: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(vulkan_parameters().expect_fail(molten_vk_workgroup_init_failure()))
    .run_async(|ctx| async move {
        run_mixed_layouts(&ctx, ShaderInput::RoundtripSpirv((1, 5))).await;
    });

#[derive(Clone, Copy)]
enum ShaderInput {
    Wgsl,
    PassthroughSpirv((u8, u8)),
    RoundtripSpirv((u8, u8)),
}

fn adapter_supports_vulkan_1_2(ctx: &TestingContext) -> bool {
    cfg_select! {
        any(
            windows,
            target_vendor = "apple",
            target_os = "linux",
            target_os = "android",
            target_os = "freebsd",
            target_os = "netbsd",
        ) => {
            const VK_1_1: u32 = (1 << 22) | (1 << 12);
            const VK_1_2: u32 = (1 << 22) | (2 << 12);
            // `wgpu-hal` requests a Vulkan 1.3 `VkInstance` whenever the loader reports
            // 1.1+ (`vulkan/instance.rs`), so SPIR-V 1.4/1.5 requires a 1.1+ instance and
            // a 1.2+ physical device.
            // SAFETY: we only inspect immutable version properties on the adapter.
            unsafe { ctx.adapter.as_hal::<wgpu::hal::vulkan::Api>() }.is_some_and(|adapter| {
                adapter.shared_instance().instance_api_version() >= VK_1_1
                    && adapter
                        .physical_device_capabilities()
                        .properties()
                        .api_version
                        >= VK_1_2
            })
        }
        _ => {
            let _ = ctx;
            false
        }
    }
}

fn compile_mixed_layout_spirv(
    version: (u8, u8),
    pipeline_options: Option<&naga::back::spv::PipelineOptions>,
) -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(MIXED_LAYOUT_SHADER).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    let words = naga::back::spv::write_vec(
        &module,
        &info,
        &naga::back::spv::Options {
            lang_version: version,
            ..Default::default()
        },
        pipeline_options,
    )
    .unwrap();
    assert_eq!(
        words[1],
        (u32::from(version.0) << 16) | (u32::from(version.1) << 8)
    );
    words
}

async fn run_mixed_layouts(ctx: &TestingContext, shader_input: ShaderInput) {
    let source = records(0);
    let uniform = records(1000);
    let destination = vec![SENTINEL; RECORD_WORDS * 8 + 16];
    let source_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mixed-layout source"),
            contents: bytemuck::cast_slice(&source),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let uniform_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mixed-layout uniform"),
            contents: bytemuck::cast_slice(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let destination_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mixed-layout destination with guard"),
            contents: bytemuck::cast_slice(&destination),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
    let entries = [
        wgpu::BindGroupEntry {
            binding: 0,
            resource: source_buffer.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 1,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &destination_buffer,
                offset: 0,
                size: NonZeroU64::new((RECORD_WORDS * 8 * 4) as u64),
            }),
        },
        wgpu::BindGroupEntry {
            binding: 2,
            resource: uniform_buffer.as_entire_binding(),
        },
    ];
    let pipeline = create_mixed_layouts_pipeline(ctx, shader_input).await;
    let actual = dispatch_and_readback(ctx, &pipeline, &entries, &destination_buffer).await;
    let (actual_lanes, guard) = actual.as_chunks::<RECORD_WORDS>();
    let actual_lanes = actual_lanes.as_array::<8>().unwrap();
    for (lane, (actual, uniform)) in actual_lanes.iter().zip(&uniform).enumerate() {
        let next_lane = (lane + 1) % 8;
        let source = &source[next_lane];
        assert_eq!(
            actual[0],
            source[0] + 100 + next_lane as u32 + uniform[0] + 38
        );
        for (offset, init) in (4..=6).zip([2, 3, 4]) {
            assert_eq!(
                actual[offset],
                source[offset] + uniform[offset] + init,
                "lane {lane}, word {offset}"
            );
        }
        for (offset, init) in (8..=10).zip([5, 6, 7]) {
            assert_eq!(
                actual[offset],
                source[offset] ^ uniform[offset] ^ init,
                "lane {lane}, word {offset}"
            );
        }
        assert_eq!(actual[16], source[16] + 7 + 11);
        assert_eq!(actual[17], source[17] + uniform[17] + 13);
        assert_eq!(
            actual[24],
            source[24] + 99 + next_lane as u32 + uniform[24],
            "lane {lane}, badge.tag"
        );
        assert_eq!(
            actual[28],
            source[28] + uniform[28] + 58,
            "lane {lane}, badge.pair.x"
        );
        assert_eq!(
            actual[29],
            source[29] + uniform[29] + 62,
            "lane {lane}, badge.pair.y"
        );
    }
    assert_eq!(guard, [SENTINEL; 16]);
}

#[apply(gpu_test!)]
static WORKGROUP_ATOMIC_ARRAY_LAYOUTS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(wgsl_parameters().expect_fail(molten_vk_workgroup_init_failure()))
    .run_async(|ctx| async move {
        let shader = r#"
            @group(0) @binding(0) var<storage, read_write> result_data: array<atomic<u32>, 4>;
            var<workgroup> counters: array<atomic<u32>, 4>;
            @compute @workgroup_size(32)
            fn main(@builtin(local_invocation_index) lane: u32) {
                if lane < 4u { atomicStore(&counters[lane], 0u); }
                workgroupBarrier();
                atomicAdd(&counters[lane % 4u], lane + 1u);
                workgroupBarrier();
                if lane < 4u { atomicStore(&result_data[lane], atomicLoad(&counters[lane])); }
            }
        "#;
        let destination = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("atomic workgroup layout result with guard"),
                contents: bytemuck::cast_slice(&[SENTINEL; 8]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let entries = [wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &destination,
                offset: 0,
                size: NonZeroU64::new(16),
            }),
        }];
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("atomic workgroup layout regression"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(shader)),
            });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("atomic workgroup layout regression"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let actual = dispatch_and_readback(&ctx, &pipeline, &entries, &destination).await;
        assert_eq!(
            actual,
            [120, 128, 136, 144, SENTINEL, SENTINEL, SENTINEL, SENTINEL]
        );
    });

async fn create_mixed_layouts_pipeline(
    ctx: &TestingContext,
    shader_input: ShaderInput,
) -> wgpu::ComputePipeline {
    let pipeline_options = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: "main".into(),
    };
    let passthrough_label = match shader_input {
        ShaderInput::PassthroughSpirv((major, minor)) => {
            Some(format!("mixed_layout_passthrough_spv_{major}_{minor}"))
        }
        ShaderInput::Wgsl | ShaderInput::RoundtripSpirv(_) => None,
    };
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = match shader_input {
        ShaderInput::PassthroughSpirv(version) => {
            let words = compile_mixed_layout_spirv(version, Some(&pipeline_options));
            // SAFETY: `MIXED_LAYOUT_SHADER` was validated by `naga::valid::Validator`
            // and lowered by `spv-out`, and its entry point, `(8, 1, 1)` workgroup size, and
            // three buffer bindings match the descriptor and `explicit_layout` below.
            unsafe {
                ctx.device.create_shader_module_passthrough(
                    wgpu::ShaderModuleDescriptorPassthrough {
                        label: passthrough_label.as_deref(),
                        entry_points: Cow::Owned(vec![wgpu::PassthroughShaderEntryPoint {
                            name: "main".into(),
                            workgroup_size: (8, 1, 1),
                        }]),
                        spirv: Some(Cow::Owned(words)),
                        ..Default::default()
                    },
                )
            }
        }
        ShaderInput::RoundtripSpirv(version) => {
            let words = compile_mixed_layout_spirv(version, None);
            ctx.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("workgroup layout roundtrip regression"),
                    source: wgpu::ShaderSource::SpirV(Cow::Owned(words)),
                })
        }
        ShaderInput::Wgsl => ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("workgroup layout regression"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(MIXED_LAYOUT_SHADER)),
            }),
    };
    if let Some(error) = scope.pop().await {
        panic!("{error}: {:?}", shader.get_compilation_info().await);
    }
    let explicit_layout = passthrough_label.as_deref().map(|label| {
        let layout_entries: Vec<_> = [
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Uniform,
        ]
        .into_iter()
        .enumerate()
        .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
        let group = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &layout_entries,
            });
        ctx.device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&group)],
                immediate_size: 0,
            })
    });
    ctx.device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: passthrough_label
                .as_deref()
                .or(Some("workgroup layout regression")),
            layout: explicit_layout.as_ref(),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
}

async fn dispatch_and_readback(
    ctx: &TestingContext,
    pipeline: &wgpu::ComputePipeline,
    entries: &[wgpu::BindGroupEntry<'_>],
    result: &wgpu::Buffer,
) -> Vec<u32> {
    let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("workgroup layout regression"),
        layout: &pipeline.get_bind_group_layout(0),
        entries,
    });
    let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("workgroup layout readback"),
        size: result.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(result, 0, &readback, 0, result.size());
    ctx.queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, Result::unwrap);
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    let data = readback.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice(&data).to_vec()
}
