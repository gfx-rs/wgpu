use std::num::NonZeroU64;

use wgpu_test::{
    apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(SUBGROUP_OPERATIONS);
    vec.push(SUBGROUP_OPERATIONS_UPPER_LANES);
}

const THREAD_COUNT: u64 = 128;
const TEST_COUNT: u32 = 37;
const UPPER_LANES_TEST_COUNT: u32 = 14;

#[apply(gpu_test!)]
static SUBGROUP_OPERATIONS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters {
        required_features: wgpu::Features::SUBGROUP,
        required_limits: wgpu::Limits::downlevel_defaults(),
        // Expect metal to fail on tests involving operations in divergent control flow
        // <https://github.com/gfx-rs/wgpu/issues/10019>
        //
        // Newlines are included in the panic message to ensure that _additional_ failures
        // are not matched against.
        failures: [
            wgpu_test::FailureCase::molten_vk(),
            wgpu_test::FailureCase::backend(wgpu::Backends::METAL),
        ]
        .into_iter()
        .map(|case| {
            case
                // 26.0 fails only test 28, and not on thread 0
                .panic("thread 1 failed tests: 28,\n")
                // 14.3 fails 27 and 28
                .panic("thread 0 failed tests: 27,\nthread 1 failed tests: 27, 28,\n")
                // Intel Iris Plus 655 on 14.4 fails only 27, on every thread
                .panic("thread 0 failed tests: 27,\nthread 1 failed tests: 27,\n")
                // Prior versions fail 27, 28, and 29
                .panic("thread 0 failed tests: 27, 29,\nthread 1 failed tests: 27, 28, 29,\n")
                // macOS 27 passes all tests. CI runners with the same guest version can pass or fail.
                .flaky()
        })
        .collect(),
        ..Default::default()
    })
    .run_sync(|ctx| run(ctx, wgpu::include_wgsl!("shader.wgsl"), TEST_COUNT));

// Lanes 32-63 of 64-wide subgroups (AMD GPUs on Metal), with no divergent control flow.
#[apply(gpu_test!)]
static SUBGROUP_OPERATIONS_UPPER_LANES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters {
        required_features: wgpu::Features::SUBGROUP,
        required_limits: wgpu::Limits::downlevel_defaults(),
        ..Default::default()
    })
    .run_sync(|ctx| {
        run(
            ctx,
            wgpu::include_wgsl!("upper_lanes.wgsl"),
            UPPER_LANES_TEST_COUNT,
        )
    });

fn run(ctx: TestingContext, shader: wgpu::ShaderModuleDescriptor<'_>, test_count: u32) {
    let device = &ctx.device;

    let storage_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: THREAD_COUNT * size_of::<u64>() as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bind group layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(THREAD_COUNT * size_of::<u64>() as u64),
            },
            count: None,
        }],
    });

    let cs_module = device.create_shader_module(shader);

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("main"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout),
        module: &cs_module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: storage_buffer.as_entire_binding(),
        }],
        layout: &bind_group_layout,
        label: Some("bind group"),
    });

    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        cpass.set_pipeline(&compute_pipeline);
        cpass.set_bind_group(0, &bind_group, &[]);
        cpass.dispatch_workgroups(1, 1, 1);
    }
    ctx.queue.submit(Some(encoder.finish()));

    wgpu::util::DownloadBuffer::read_buffer(
        device,
        &ctx.queue,
        &storage_buffer.slice(..),
        move |mapping_buffer_view| {
            let mapping_buffer_view = mapping_buffer_view.unwrap();
            let result: &[u64; THREAD_COUNT as usize] = bytemuck::from_bytes(&mapping_buffer_view);
            let expected_mask = (1u64 << test_count) - 1; // generate full mask
            let expected_array = [expected_mask; THREAD_COUNT as usize];
            if result != &expected_array {
                use std::fmt::Write;
                let mut msg = String::new();
                writeln!(
                    &mut msg,
                    "Got from GPU:\n{result:x?}\n  expected:\n{expected_array:x?}",
                )
                .unwrap();
                for (thread, (result, expected)) in result
                    .iter()
                    .zip(expected_array)
                    .enumerate()
                    .filter(|(_, (r, e))| *r != e)
                {
                    write!(&mut msg, "thread {thread} failed tests:").unwrap();
                    let difference = result ^ expected;
                    for i in (0..u64::BITS).filter(|i| (difference & (1 << i)) != 0) {
                        write!(&mut msg, " {i},").unwrap();
                    }
                    writeln!(&mut msg).unwrap();
                }
                panic!("{}", msg);
            }
        },
    );
}
