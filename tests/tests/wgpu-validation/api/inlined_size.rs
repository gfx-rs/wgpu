//! Tests for the limit on the inlined size of an entry point.

use wgpu_test::valid;

/// An entry point over the limit is an internal error at pipeline creation.
/// Shader module creation and other entry points are not affected.
#[test]
fn inlined_size_limit() {
    let (device, _queue) = wgpu::Device::noop(&Default::default());

    // Each `levelN` calls `levelN-1` twice, so the inlined size of `level63`
    // is more than 2^64.
    let mut source = String::from("fn level0(p: ptr<function, f32>) { *p += 1.0; }\n");
    for i in 1..64 {
        let prev = i - 1;
        source +=
            &format!("fn level{i}(p: ptr<function, f32>) {{ level{prev}(p); level{prev}(p); }}\n");
    }
    source += "@compute @workgroup_size(1) fn small() { var x = 0.0; level4(&x); }\n";
    source += "@compute @workgroup_size(1) fn big() { var x = 0.0; level63(&x); }\n";

    let module = valid(&device, || {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        })
    });

    let pipeline = |entry_point| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        })
    };

    valid(&device, || pipeline("small"));

    let scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
    pipeline("big");
    let error = pollster::block_on(scope.pop());
    assert!(
        matches!(
            error,
            Some(wgpu::Error::Internal { ref description, .. })
                if description.contains("if all calls were inlined")
        ),
        "{error:?}"
    );
}
