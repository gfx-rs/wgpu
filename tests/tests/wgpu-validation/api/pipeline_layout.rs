//! Tests of [`wgpu::PipelineLayout`] and related.

use wgpu_test::fail;

/// More bind group layouts than `wgpu-core` can ever hold must be reported as a
/// validation error, not panic in the `wgpu` wrapper.
#[test]
fn reject_bind_group_layouts_over_max_bind_groups() {
    let (device, _queue) = wgpu::Device::noop(&Default::default());

    fail(
        &device,
        || {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                bind_group_layouts: &[None; 9],
                ..Default::default()
            })
        },
        Some("Bind group layout count 9 exceeds device bind group limit 4"),
    );
}
