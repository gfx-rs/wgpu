use std::borrow::Cow;

use wgpu::{Features, SubgroupSize};
use wgpu_test::{
    apply, fail, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.push(SUBGROUP_SIZE_FIXED);
    tests.push(SUBGROUP_SIZE_FULL);
    tests.push(SUBGROUP_SIZE_INVALID);
    tests.push(SUBGROUP_SIZE_INVALID_WORKGROUP_SIZE);
    tests.push(SUBGROUP_SIZE_CONFLICTING);
    tests.push(SUBGROUP_SIZE_UNSUPPORTED_STAGE);
    tests.push(SUBGROUP_SIZE_MISSING_FEATURE);
}

/// A multiple of every possible subgroup size.
const WORKGROUP_SIZE: u32 = 128;

/// Writes the size of each invocation's subgroup and the number of invocations active in it.
const SHADER: &str = "
@group(0) @binding(0) var<storage, read_write> output: array<vec2<u32>, 128>;

@compute @workgroup_size(128)
fn main(
    @builtin(local_invocation_index) index: u32,
    @builtin(subgroup_size) subgroup_size: u32,
) {
    output[index] = vec2(subgroup_size, subgroupAdd(1u));
}
";

fn parameters(features: Features) -> TestParameters {
    TestParameters::default()
        .features(Features::PASSTHROUGH_SHADERS | features)
        .limits(wgpu::Limits::downlevel_defaults())
}

#[apply(gpu_test!)]
static SUBGROUP_SIZE_FIXED: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters(
        Features::SUBGROUP | Features::SUBGROUP_SIZE_CONTROL,
    ))
    .run_async(|ctx| async move {
        // The driver is unlikely to pick the smallest size by itself.
        let size = ctx.adapter_info.subgroup_min_size;
        let subgroups = run(&ctx, SubgroupSize::Fixed(size)).await;
        assert_eq!(subgroups, [[size, size]; WORKGROUP_SIZE as usize]);
    });

#[apply(gpu_test!)]
static SUBGROUP_SIZE_FULL: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters(
        Features::SUBGROUP | Features::SUBGROUP_SIZE_CONTROL,
    ))
    .run_async(|ctx| async move {
        for [size, active] in run(&ctx, SubgroupSize::Full).await {
            assert_eq!(size, active);
        }
    });

#[apply(gpu_test!)]
static SUBGROUP_SIZE_INVALID: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters(Features::SUBGROUP_SIZE_CONTROL))
    .run_sync(|ctx| {
        let below_min = ctx.adapter_info.subgroup_min_size / 2;
        let above_max = ctx.adapter_info.subgroup_max_size * 2;
        let not_a_power_of_two = 3;
        for size in [below_min, above_max, not_a_power_of_two] {
            fail(
                &ctx.device,
                || create_module(&ctx, &[entry_point(SubgroupSize::Fixed(size))]),
                Some("is not a power of two in"),
            );
        }
    });

#[apply(gpu_test!)]
static SUBGROUP_SIZE_INVALID_WORKGROUP_SIZE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters(Features::SUBGROUP_SIZE_CONTROL))
    .run_sync(|ctx| {
        let max = ctx.adapter_info.subgroup_max_size;
        for subgroup_size in [SubgroupSize::Full, SubgroupSize::Fixed(max)] {
            for x in [0, max + 1] {
                let entry_point = wgpu::PassthroughShaderEntryPoint {
                    workgroup_size: (x, 1, 1),
                    ..entry_point(subgroup_size)
                };
                fail(
                    &ctx.device,
                    || create_module(&ctx, &[entry_point]),
                    Some("expected a non-zero multiple of"),
                );
            }
        }
    });

#[apply(gpu_test!)]
static SUBGROUP_SIZE_CONFLICTING: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters(Features::SUBGROUP_SIZE_CONTROL))
    .run_sync(|ctx| {
        let entry_points = [SubgroupSize::Full, SubgroupSize::Auto].map(entry_point);
        fail(
            &ctx.device,
            || create_module(&ctx, &entry_points),
            Some("is listed with different subgroup sizes"),
        );
    });

#[apply(gpu_test!)]
static SUBGROUP_SIZE_UNSUPPORTED_STAGE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters(Features::SUBGROUP_SIZE_CONTROL))
    .run_sync(|ctx| {
        let module = create_module(&ctx, &[entry_point(SubgroupSize::Full)]);
        let layout = ctx.device.create_pipeline_layout(&Default::default());
        let descriptor = wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        };
        fail(
            &ctx.device,
            || ctx.device.create_render_pipeline(&descriptor),
            Some("is only supported in stages"),
        );
    });

#[apply(gpu_test!)]
static SUBGROUP_SIZE_MISSING_FEATURE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters(Features::empty()))
    .run_sync(|ctx| {
        fail(
            &ctx.device,
            || create_module(&ctx, &[entry_point(SubgroupSize::Full)]),
            Some("SUBGROUP_SIZE_CONTROL"),
        );
    });

fn entry_point(subgroup_size: SubgroupSize) -> wgpu::PassthroughShaderEntryPoint<'static> {
    wgpu::PassthroughShaderEntryPoint {
        name: "main".into(),
        workgroup_size: (WORKGROUP_SIZE, 1, 1),
        subgroup_size,
    }
}

fn create_module(
    ctx: &TestingContext,
    entry_points: &[wgpu::PassthroughShaderEntryPoint<'_>],
) -> wgpu::ShaderModule {
    let module = naga::front::wgsl::parse_str(SHADER).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SUBGROUP,
    )
    .validate(&module)
    .unwrap();
    let options = naga::back::spv::Options {
        lang_version: (1, 3),
        ..Default::default()
    };
    let spirv = naga::back::spv::write_vec(&module, &info, &options, None).unwrap();

    unsafe {
        ctx.device
            .create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                entry_points: Cow::Borrowed(entry_points),
                spirv: Some(spirv.into()),
                ..Default::default()
            })
    }
}

/// Runs [`SHADER`] and returns what each invocation wrote.
async fn run(
    ctx: &TestingContext,
    subgroup_size: SubgroupSize,
) -> [[u32; 2]; WORKGROUP_SIZE as usize] {
    let device = &ctx.device;

    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: size_of::<[[u32; 2]; WORKGROUP_SIZE as usize]>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&layout),
        module: &create_module(ctx, &[entry_point(subgroup_size)]),
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    ctx.queue.submit([encoder.finish()]);

    let (sender, receiver) = std::sync::mpsc::channel();
    wgpu::util::DownloadBuffer::read_buffer(device, &ctx.queue, &buffer.slice(..), move |data| {
        sender.send(*bytemuck::from_bytes(&data.unwrap())).unwrap();
    });
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    receiver.recv().unwrap()
}
