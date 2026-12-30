//! Arrays with a stride that is larger than the default stride in WGSL.
//!
//! WGSL cannot express these arrays, so the shader is GLSL.

use std::borrow::Cow;

use wgpu::util::DeviceExt;
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
    TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([STD140_ARRAY_UNIFORM, STD140_ARRAY_STORAGE]);
}

#[apply(gpu_test!)]
static STD140_ARRAY_UNIFORM: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().limits(wgpu::Limits::downlevel_defaults()))
    .run_async(|ctx| async move {
        read_std140_arrays(ctx, "uniform", wgpu::BufferBindingType::Uniform).await;
    });

#[apply(gpu_test!)]
static STD140_ARRAY_STORAGE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .limits(wgpu::Limits::downlevel_defaults())
            // Naga writes all storage buffers as std430 in GLSL.
            .expect_fail(FailureCase::backend(wgpu::Backends::GL)),
    )
    .run_async(|ctx| async move {
        let ty = wgpu::BufferBindingType::Storage { read_only: true };
        read_std140_arrays(ctx, "readonly buffer", ty).await;
    });

/// Read each member of a std140 block that has arrays, and check that it is at the correct offset.
async fn read_std140_arrays(ctx: TestingContext, storage: &str, ty: wgpu::BufferBindingType) {
    let shader = format!(
        "#version 450
        layout(local_size_x = 1) in;

        layout(std140, set = 0, binding = 0) {storage} Data {{
            float scalars[3];
            vec2 vectors[2];
            float last;
        }} data;

        layout(std430, set = 0, binding = 1) buffer Output {{
            float values[8];
        }} o;

        void main() {{
            for (int i = 0; i < 3; i++) {{
                o.values[i] = data.scalars[i];
            }}
            for (int i = 0; i < 2; i++) {{
                o.values[3 + 2 * i] = data.vectors[i].x;
                o.values[4 + 2 * i] = data.vectors[i].y;
            }}
            o.values[7] = data.last;
        }}"
    );
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Glsl {
                shader: Cow::Owned(shader),
                stage: naga::ShaderStage::Compute,
                defines: &[],
            },
        });

    // Each value is its own index, so the shader returns the offset that it reads, divided by 4.
    let input: [f32; 24] = core::array::from_fn(|i| i as f32);
    let expected: [f32; 8] = [0.0, 4.0, 8.0, 12.0, 13.0, 16.0, 17.0, 20.0];

    let input_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&input),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE,
        });
    let output_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: size_of_val(&expected) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: size_of_val(&expected) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let buffer_entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let bind_group_layout = ctx
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                buffer_entry(0, ty),
                buffer_entry(1, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });
    let pipeline_layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback_buffer, 0, None);
    ctx.queue.submit([encoder.finish()]);

    readback_buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, Result::unwrap);
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    let mapped = readback_buffer.slice(..).get_mapped_range().unwrap();
    assert_eq!(bytemuck::cast_slice::<u8, f32>(&mapped), expected);
}
