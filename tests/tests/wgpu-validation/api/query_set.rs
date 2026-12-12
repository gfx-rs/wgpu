//! Tests of [`wgpu::QuerySet`].

use wgpu_test::{fail, valid};

/// WebGPU allows creating a query set with no queries. None of its queries can
/// be used, so resolving any of them is still an error.
#[test]
fn zero_count_query_set() {
    let (device, _queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());

    let query_set = valid(&device, || {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Occlusion,
            count: 0,
        })
    });

    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256,
        usage: wgpu::BufferUsages::QUERY_RESOLVE,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.resolve_query_set(&query_set, 0..1, &buffer, 0);
    fail(
        &device,
        || encoder.finish(),
        Some("would overrun the query set of size 0"),
    );
}
