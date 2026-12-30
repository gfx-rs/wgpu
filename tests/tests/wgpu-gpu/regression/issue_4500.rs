use wgpu::util::DeviceExt;
use wgpu_test::{
    apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(ISSUE_4500_WORKGROUP_UNIFORM_LOAD);
}

/// See <https://github.com/gfx-rs/wgpu/issues/4500>.
#[apply(gpu_test!)]
static ISSUE_4500_WORKGROUP_UNIFORM_LOAD: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(wgpu::DownlevelFlags::COMPUTE_SHADERS)
            .limits(wgpu::Limits::downlevel_defaults()),
    )
    .run_async(test_impl);

const WORKGROUP_SIZE: u32 = 64;
const WORKGROUPS: u32 = 1024;

async fn test_impl(ctx: TestingContext) {
    let in_entry_point = count_invocations(&ctx, "in_entry_point").await;
    let in_helper_function = count_invocations(&ctx, "in_helper_function").await;

    let expected = WORKGROUP_SIZE * WORKGROUPS;
    assert_eq!(
        (in_entry_point, in_helper_function),
        (expected, expected),
        "invocation counts for (in_entry_point, in_helper_function)"
    );
}

async fn count_invocations(ctx: &TestingContext, entry_point: &str) -> u32 {
    let shader = ctx
        .device
        .create_shader_module(wgpu::include_wgsl!("issue_4500.wgsl"));

    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        });

    let flag = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&0u32),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let output = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: flag.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(WORKGROUPS, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 4);
    ctx.queue.submit([encoder.finish()]);

    readback.map_async(wgpu::MapMode::Read, .., Result::unwrap);
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();

    let mapped = readback.get_mapped_range(..).unwrap();
    bytemuck::pod_read_unaligned(&mapped)
}
