//! Tests of [`wgpu::Sampler`] and related.

use wgpu_test::{fail, valid};

fn sampler_with_lod(device: &wgpu::Device, lod_min_clamp: f32, lod_max_clamp: f32) {
    let _ = device.create_sampler(&wgpu::SamplerDescriptor {
        lod_min_clamp,
        lod_max_clamp,
        ..Default::default()
    });
}

/// `NaN` and infinite LOD clamps must be rejected before they reach the HAL.
#[test]
fn reject_non_finite_lod_clamps() {
    let (device, _queue) = wgpu::Device::noop(&Default::default());

    for (min, max) in [
        (f32::NAN, 32.0),
        (f32::INFINITY, f32::INFINITY),
        (f32::NEG_INFINITY, 32.0),
    ] {
        fail(
            &device,
            || sampler_with_lod(&device, min, max),
            Some("Invalid lodMinClamp"),
        );
    }

    for max in [f32::NAN, f32::INFINITY] {
        fail(
            &device,
            || sampler_with_lod(&device, 0.0, max),
            Some("Invalid lodMaxClamp"),
        );
    }
}

#[test]
fn accept_finite_lod_clamps() {
    let (device, _queue) = wgpu::Device::noop(&Default::default());

    valid(&device, || sampler_with_lod(&device, 0.0, 32.0));
    valid(&device, || sampler_with_lod(&device, 0.0, 0.0));
    valid(&device, || sampler_with_lod(&device, 1.5, 1.5));
}
