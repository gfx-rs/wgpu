//! A shader may use any `@group` index. The `max_bind_groups` limit is
//! checked when a pipeline is created, not when the shader module is.

use wgpu_test::{fail, valid};

const SHADER: &str = "
    @group(7) @binding(0) var<storage> a: u32;
    @compute @workgroup_size(1) fn main() { _ = a; }
";

#[test]
fn group_index_limit_checked_at_pipeline_creation() {
    let (device, _queue) = wgpu::Device::noop(&Default::default());
    assert_eq!(device.limits().max_bind_groups, 4);

    let module = valid(&device, || {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        })
    });

    fail(
        &device,
        || {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            })
        },
        Some("exceeds the device's `max_bind_groups` limit of 4"),
    );

    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[],
        immediate_size: 0,
    });
    fail(
        &device,
        || {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&layout),
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            })
        },
        Some("exceeds the device's `max_bind_groups` limit of 4"),
    );
}
