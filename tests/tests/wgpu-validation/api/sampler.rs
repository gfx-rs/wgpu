//! Tests of sampler descriptor validation.

/// Creates a sampler with the given LOD clamps and returns the validation
/// error captured by a scoped error handler, if any.
fn create_sampler_error(
    device: &wgpu::Device,
    lod_min_clamp: f32,
    lod_max_clamp: f32,
) -> Option<wgpu::Error> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        lod_min_clamp,
        lod_max_clamp,
        ..Default::default()
    });
    pollster::block_on(scope.pop())
}

/// Non-finite LOD clamps must be rejected with a validation error instead of
/// being forwarded to the backend. See <https://github.com/gfx-rs/wgpu/issues/11094>.
#[test]
fn non_finite_lod_clamps() {
    let (device, _queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());

    for (lod_min_clamp, lod_max_clamp) in [
        (f32::NAN, 1.0),
        (f32::INFINITY, f32::INFINITY),
        (f32::NEG_INFINITY, 1.0),
        (0.0, f32::NAN),
        (0.0, f32::INFINITY),
        (0.0, f32::NEG_INFINITY),
    ] {
        let error = create_sampler_error(&device, lod_min_clamp, lod_max_clamp);
        assert!(
            matches!(error, Some(wgpu::Error::Validation { .. })),
            "({lod_min_clamp}, {lod_max_clamp}) did not produce a validation error: {error:?}"
        );
    }
}

/// Finite LOD clamps within range are accepted, and out-of-range finite
/// values are still rejected.
#[test]
fn finite_lod_clamps() {
    let (device, _queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());

    for (lod_min_clamp, lod_max_clamp) in [(0.0, 32.0), (0.0, 0.0), (1.5, 2.5)] {
        let error = create_sampler_error(&device, lod_min_clamp, lod_max_clamp);
        assert!(
            error.is_none(),
            "({lod_min_clamp}, {lod_max_clamp}) produced an unexpected error: {error:?}"
        );
    }

    for (lod_min_clamp, lod_max_clamp) in [(-1.0, 1.0), (2.0, 1.0)] {
        let error = create_sampler_error(&device, lod_min_clamp, lod_max_clamp);
        assert!(
            matches!(error, Some(wgpu::Error::Validation { .. })),
            "({lod_min_clamp}, {lod_max_clamp}) did not produce a validation error: {error:?}"
        );
    }
}
