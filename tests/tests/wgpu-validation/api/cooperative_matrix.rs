use wgpu::*;
use wgpu_test::{fail, valid};

fn multiply_add_shader(config: &CooperativeMatrixProperties) -> String {
    let scalar = |ty| match ty {
        CooperativeScalarType::F16 => "f16",
        CooperativeScalarType::F32 => "f32",
        CooperativeScalarType::I32 => "i32",
        CooperativeScalarType::U32 => "u32",
    };
    let ab = scalar(config.ab_type);
    let cr = scalar(config.cr_type);
    let CooperativeMatrixProperties {
        m_size: m,
        n_size: n,
        k_size: k,
        ..
    } = *config;
    format!(
        "enable f16;
        enable wgpu_cooperative_matrix;

        @compute @workgroup_size(32)
        fn main() {{
            var a: coop_mat{k}x{m}<{ab}, A>;
            var b: coop_mat{n}x{k}<{ab}, B>;
            var c: coop_mat{n}x{m}<{cr}, C>;
            c = coopMultiplyAdd(a, b, c);
        }}"
    )
}

/// A shader may use a cooperative matrix configuration only if the adapter reports it.
#[test]
fn shader_configuration_must_be_reported() {
    let instance = Instance::new(InstanceDescriptor {
        backends: Backends::NOOP,
        backend_options: BackendOptions {
            noop: NoopBackendOptions::enabled(),
            ..Default::default()
        },
        ..InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&RequestAdapterOptions::default())).unwrap();
    let (device, _queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
        required_features: Features::EXPERIMENTAL_COOPERATIVE_MATRIX | Features::SHADER_F16,
        // SAFETY: the noop backend does not execute anything.
        experimental_features: unsafe { ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .unwrap();

    let reported = adapter.cooperative_matrix_properties();
    let scalars = [CooperativeScalarType::F16, CooperativeScalarType::F32];
    let sizes = [8, 16];
    let mut rejected = 0;
    for (m_size, n_size, k_size) in itertools::iproduct!(sizes, sizes, sizes) {
        for (ab_type, cr_type) in itertools::iproduct!(scalars, scalars) {
            let config = CooperativeMatrixProperties {
                m_size,
                n_size,
                k_size,
                ab_type,
                cr_type,
                saturating_accumulation: false,
            };
            let create = || {
                device.create_shader_module(ShaderModuleDescriptor {
                    label: None,
                    source: ShaderSource::Wgsl(multiply_add_shader(&config).into()),
                })
            };
            if reported.contains(&config) {
                valid(&device, create);
            } else {
                fail(&device, create, None);
                rejected += 1;
            }
        }
    }
    assert_eq!(rejected, 32 - reported.len());
}
