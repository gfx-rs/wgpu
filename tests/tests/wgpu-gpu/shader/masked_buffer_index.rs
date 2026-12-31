//! Storage buffer accesses whose index is a masked value with high bits set.
//! Qualcomm's Adreno 740 driver dropped the store and read zero for
//! `a[x & 0x3fffffff]` with bit 31 of `x` set, under `robustBufferAccess2`.

use wgpu::{util::DeviceExt, DownlevelFlags, Limits};
use wgpu_test::{apply, gpu_test, GpuTestConfiguration, TestParameters};

pub fn all_tests(vec: &mut Vec<wgpu_test::GpuTestInitializer>) {
    vec.push(MASKED_BUFFER_INDEX);
}

#[apply(gpu_test!)]
static MASKED_BUFFER_INDEX: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(DownlevelFlags::COMPUTE_SHADERS)
            .limits(Limits::downlevel_defaults()),
    )
    .run_async(|ctx| async move {
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(
                    r#"
                    @group(0) @binding(0) var<storage, read> packed: array<u32>;
                    @group(0) @binding(1) var<storage, read_write> data: array<u32>;
                    @compute @workgroup_size(1)
                    fn main() {
                        let i = packed[0] & 0x3fffffffu;
                        data[i] = data[i] + 100u;
                    }
                    "#
                    .into(),
                ),
            });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            });
        let packed = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&[0x8000_0002u32]),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let initial = [10u32, 11, 12, 13];
        let data = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&initial),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: packed.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: data.as_entire_binding(),
                },
            ],
        });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&data, 0, &readback, 0, 16);
        ctx.queue.submit([encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        let got: [u32; 4] =
            bytemuck::pod_read_unaligned(&readback.slice(..).get_mapped_range().unwrap());
        assert_eq!(got, [10, 11, 112, 13]);
    });
