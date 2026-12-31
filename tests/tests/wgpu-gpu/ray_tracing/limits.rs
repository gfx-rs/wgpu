use wgpu::wgt::{
    AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, BlasGeometrySizeDescriptors,
};
use wgpu::{
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType,
    BlasTriangleGeometrySizeDescriptor, CreateBlasDescriptor, CreateTlasDescriptor, Limits,
    ShaderStages, VertexFormat,
};
use wgpu_test::{apply, fail, gpu_test, GpuTestConfiguration, TestParameters, TestingContext};

pub fn all_tests(tests: &mut Vec<wgpu_test::GpuTestInitializer>) {
    tests.push(LIMITS_HIT);
}

#[apply(gpu_test!)]
static LIMITS_HIT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .limits(Limits {
                max_blas_primitive_count: 3,
                max_blas_geometry_count: 2,
                max_tlas_instance_count: 1,
                max_acceleration_structures_per_shader_stage: 1,
                ..Limits::default()
            })
            .features(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
            .enable_noop(),
    )
    .run_sync(hit_limits);

fn hit_limits(ctx: TestingContext) {
    let check_blas = |sizes, error: Option<&'static str>| {
        wgpu_test::fail_if(
            &ctx.device,
            error.is_some(),
            || {
                ctx.device.create_blas(
                    &CreateBlasDescriptor {
                        label: None,
                        flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
                        update_mode: AccelerationStructureUpdateMode::Build,
                    },
                    sizes,
                )
            },
            error,
        );
    };
    let triangle = |vertex_count, index_count: Option<u32>| BlasTriangleGeometrySizeDescriptor {
        vertex_format: VertexFormat::Float32x3,
        vertex_count,
        index_format: index_count.map(|_| wgpu::IndexFormat::Uint32),
        index_count,
        flags: AccelerationStructureGeometryFlags::empty(),
    };
    let triangles = |descriptors| BlasGeometrySizeDescriptors::Triangles { descriptors };
    let aabb = |primitive_count| wgpu::BlasAABBGeometrySizeDescriptor {
        primitive_count,
        flags: AccelerationStructureGeometryFlags::empty(),
    };
    let boxes = |a, b| BlasGeometrySizeDescriptors::AABBs {
        descriptors: vec![aabb(a), aabb(b)],
    };
    let over_limit = Some("max_blas_primitive_count");

    check_blas(
        triangles(vec![triangle(3, None); 3]),
        Some("max_blas_geometry_count"),
    );
    check_blas(triangles(vec![triangle(9, None)]), None);
    check_blas(triangles(vec![triangle(12, None)]), over_limit);
    check_blas(triangles(vec![triangle(3, Some(12))]), over_limit);

    let mixed = |indices| triangles(vec![triangle(3, None), triangle(3, Some(indices))]);
    check_blas(mixed(6), None);
    check_blas(mixed(9), over_limit);
    check_blas(boxes(1, 2), None);
    check_blas(boxes(2, 2), over_limit);
    check_blas(boxes(u32::MAX, 1), over_limit);

    fail(
        &ctx.device,
        || {
            let _ = ctx.device.create_tlas(&CreateTlasDescriptor {
                label: None,
                max_instances: 2,
                flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: AccelerationStructureUpdateMode::Build,
            });
        },
        None,
    );
    fail(
        &ctx.device,
        || {
            let _ = ctx
                .device
                .create_bind_group_layout(&BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[
                        BindGroupLayoutEntry {
                            binding: 0,
                            visibility: ShaderStages::COMPUTE,
                            ty: BindingType::AccelerationStructure {
                                vertex_return: false,
                            },
                            count: None,
                        },
                        BindGroupLayoutEntry {
                            binding: 1,
                            visibility: ShaderStages::COMPUTE,
                            ty: BindingType::AccelerationStructure {
                                vertex_return: false,
                            },
                            count: None,
                        },
                    ],
                });
        },
        None,
    );
}
