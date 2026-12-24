use wgpu::Features;
use wgpu_test::{
    apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(SHADER_SUBGROUP_CLOCK);
}

#[apply(gpu_test!)]
static SHADER_SUBGROUP_CLOCK: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::SHADER_SUBGROUP_CLOCK)
            .limits(wgpu::Limits::downlevel_defaults()),
    )
    .run_sync(test);

/// Check that the clock advances while the shader does some work.
fn test(ctx: TestingContext) {
    let source = "
        enable wgpu_shader_clock;

        struct Output {
            start: vec2<u32>,
            end: vec2<u32>,
            value: u32,
        }

        @group(0) @binding(0)
        var<storage, read_write> output: Output;

        @compute @workgroup_size(1)
        fn main() {
            let start = readSubgroupClock();
            // `value` starts out as zero, but the compiler can't know that.
            var value = output.value;
            for (var i = 0u; i < 1000u; i++) {
                value = value * 1664525u + 1013904223u;
                output.value = value;
            }
            let end = readSubgroupClock();
            output.start = start;
            output.end = end;
        }
        ";

    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 24,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });

    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    ctx.queue.submit([encoder.finish()]);

    let (sender, receiver) = std::sync::mpsc::channel();
    wgpu::util::DownloadBuffer::read_buffer(
        &ctx.device,
        &ctx.queue,
        &buffer.slice(..),
        move |data| {
            let data = data.unwrap();
            let words: &[u32] = bytemuck::cast_slice(&data);
            sender
                .send([words[0], words[1], words[2], words[3]])
                .unwrap();
        },
    );
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();

    let [start_low, start_high, end_low, end_high] = receiver.recv().unwrap();
    let start = (u64::from(start_high) << 32) | u64::from(start_low);
    let end = (u64::from(end_high) << 32) | u64::from(end_low);
    assert!(end > start, "clock did not advance: {start} -> {end}");
}
