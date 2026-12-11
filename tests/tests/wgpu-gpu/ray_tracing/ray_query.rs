use std::iter;

use wgpu::util::DeviceExt;
use wgpu::{
    AccelerationStructureFlags, BindGroupDescriptor, BindGroupEntry, BufferAddress,
    BufferDescriptor, BufferUsages, CommandEncoderDescriptor, ComputePassDescriptor,
    ComputePipelineDescriptor, Features, Limits, PipelineCompilationOptions, PollType,
    ShaderModuleDescriptor,
};

use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
    TestingContext,
};

use crate::ray_tracing::AsBuildContext;

/// Runs a test on `source`. This expects a acceleration structure to be
/// defined in binding 0 and an output buffer in binding 1 (both group 0).
/// The shader must contain a entrypoint called 'main' which is a compute
/// entry point. Runs the test and expects a 1 returned in the output buffer.
fn ray_query_test(ctx: TestingContext, source: &str) {
    let as_ctx = AsBuildContext::with_vertices(
        &ctx,
        super::Z_TRIANGLE,
        AccelerationStructureFlags::empty(),
        AccelerationStructureFlags::empty(),
    );

    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Acceleration structure build"),
        });

    encoder.build_acceleration_structures([&as_ctx.blas_build_entry()], [&as_ctx.tlas]);

    ctx.queue.submit([encoder.finish()]);

    run_ray_query(ctx, &as_ctx, source);
}

/// Runs `source` as [`ray_query_test`] does, against `as_ctx`'s TLAS, which
/// the caller has built.
fn run_ray_query(ctx: TestingContext, as_ctx: &AsBuildContext, source: &str) {
    let src = ctx.device.create_shader_module(ShaderModuleDescriptor {
        label: Some("test shader"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(source)),
    });

    let pipeline = ctx
        .device
        .create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &src,
            entry_point: Some("main"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });

    let output_buf = ctx.device.create_buffer(&BufferDescriptor {
        label: Some("output buffer"),
        size: size_of::<u32>() as _,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback_buf = ctx.device.create_buffer(&BufferDescriptor {
        label: Some("readback buffer"),
        size: size_of::<u32>() as _,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let group = ctx.device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: as_ctx.tlas.as_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: output_buf.as_entire_binding(),
            },
        ],
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Run tests"),
        });

    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());

        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    encoder.copy_buffer_to_buffer(
        &output_buf,
        0,
        &readback_buf,
        0,
        size_of::<u32>() as BufferAddress,
    );

    ctx.queue.submit([encoder.finish()]);

    readback_buf.map_async(wgpu::MapMode::Read, .., |res| res.unwrap());

    ctx.device.poll(PollType::wait_indefinitely()).unwrap();

    let mapped = readback_buf.get_mapped_range(..).unwrap();

    assert_eq!(
        u32::from_ne_bytes(<[u8; 4]>::try_from(&mapped[..]).unwrap()),
        1
    );

    drop(mapped);
    readback_buf.unmap();
}

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.push(BASIC);
    tests.push(REINITIALIZE);
    tests.push(BLAS_TRANSFORM);
}

#[apply(gpu_test!)]
static BASIC: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::EXPERIMENTAL_RAY_QUERY)
            .limits(Limits::defaults().using_minimum_supported_acceleration_structure_values())
            .disable_mtl_shader_validation()
            // Simple builds like this are likely to be affected by https://github.com/gfx-rs/wgpu/issues/9215
            .expect_fail(FailureCase::backend(wgpu::Backends::METAL).flaky()),
    )
    .run_sync(basic);

// test that simple uses of ray queries work
fn basic(ctx: TestingContext) {
    ray_query_test(ctx,
    "
    enable wgpu_ray_query;

    @group(0) @binding(0)
    var acc_struct: acceleration_structure;

    @group(0) @binding(1)
    var<storage, read_write> out: u32;

    fn near(f: f32, desired: f32, max_delta: f32) -> bool {
        let delta = f - desired;

        return (delta >= -max_delta) && (delta <= max_delta);
    }

    @compute
    @workgroup_size(1)
    fn main() {
        // First, test positive z which should hit.
        var rq_1: ray_query;

        rayQueryInitialize(&rq_1, acc_struct, RayDesc(0u, 0xFFu, 0.001, 100000.0, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0)));
        while rayQueryProceed(&rq_1) {
            rayQueryConfirmIntersection(&rq_1);
        }
        let intersection_1 = rayQueryGetCommittedIntersection(&rq_1);
        // Check that it hits a triangle and that the hit is roughly at one
        // Note: at 1.0, the next valid f32 number is + 1e-7
        let intersection_1_valid = intersection_1.kind == 1 && near(intersection_1.t, 1.0, 1.0e-5f);

        // Then test negative z which should miss.
        var rq_2: ray_query;

        rayQueryInitialize(&rq_2, acc_struct, RayDesc(0u, 0xFFu, 0.001, 100000.0, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0)));
        while rayQueryProceed(&rq_2) {
            rayQueryConfirmIntersection(&rq_2);
        }
        let intersection_2 = rayQueryGetCommittedIntersection(&rq_2);
        let intersection_2_valid = intersection_2.kind == 0;

        out = u32(intersection_1_valid && intersection_2_valid);
    }
    "
    );
}

#[apply(gpu_test!)]
static REINITIALIZE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::EXPERIMENTAL_RAY_QUERY)
            .limits(Limits::defaults().using_minimum_supported_acceleration_structure_values())
            .disable_mtl_shader_validation()
            // Simple builds like this are likely to be affected by https://github.com/gfx-rs/wgpu/issues/9215
            .expect_fail(FailureCase::backend(wgpu::Backends::METAL).flaky()),
    )
    .run_sync(reinitialize);

// test that a ray query traverses again after it is initialized a second time
// (https://github.com/gfx-rs/wgpu/issues/11156)
fn reinitialize(ctx: TestingContext) {
    ray_query_test(ctx,
    "
    enable wgpu_ray_query;

    @group(0) @binding(0)
    var acc_struct: acceleration_structure;

    @group(0) @binding(1)
    var<storage, read_write> out: u32;

    @compute
    @workgroup_size(1)
    fn main() {
        var rq: ray_query;

        // First, trace negative z, which misses, so that the traversal finishes.
        rayQueryInitialize(&rq, acc_struct, RayDesc(0u, 0xFFu, 0.001, 100000.0, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0)));
        while rayQueryProceed(&rq) {
            rayQueryConfirmIntersection(&rq);
        }
        let miss_valid = rayQueryGetCommittedIntersection(&rq).kind == 0;

        // Then trace positive z with the same query, which should hit.
        rayQueryInitialize(&rq, acc_struct, RayDesc(0u, 0xFFu, 0.001, 100000.0, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0)));
        while rayQueryProceed(&rq) {
            rayQueryConfirmIntersection(&rq);
        }
        let hit_valid = rayQueryGetCommittedIntersection(&rq).kind == 1;

        out = u32(miss_valid && hit_valid);
    }
    "
    );
}

#[apply(gpu_test!)]
static BLAS_TRANSFORM: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::EXPERIMENTAL_RAY_QUERY)
            .limits(Limits::defaults().using_minimum_supported_acceleration_structure_values())
            .disable_mtl_shader_validation(),
    )
    .run_sync(blas_transform);

// test that a BLAS geometry's transform buffer is read as a row-major 3x4 matrix
fn blas_transform(ctx: TestingContext) {
    let as_ctx = AsBuildContext::with_vertices(
        &ctx,
        super::Z_TRIANGLE,
        AccelerationStructureFlags::USE_TRANSFORM,
        AccelerationStructureFlags::empty(),
    );

    // Moves the triangle 10 along x. Read as column-major, the same twelve
    // floats would lay it flat in the plane y = 1, parallel to both rays below,
    // so both would miss.
    let transform = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("transform"),
            contents: bytemuck::cast_slice(&[
                1.0f32, 0.0, 0.0, 10.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0,
            ]),
            usage: BufferUsages::BLAS_INPUT,
        });

    // The BLAS and the TLAS are built in submissions of their own, each
    // waited for, so the test does not depend on the ordering between the two
    // builds that https://github.com/gfx-rs/wgpu/issues/9215 lacks on Metal.
    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor {
            label: Some("BLAS build"),
        });
    encoder.build_acceleration_structures(
        [&as_ctx.blas_build_entry_with_transform(Some(&transform))],
        iter::empty(),
    );
    ctx.queue.submit([encoder.finish()]);
    ctx.device.poll(PollType::wait_indefinitely()).unwrap();

    let mut encoder = ctx
        .device
        .create_command_encoder(&CommandEncoderDescriptor {
            label: Some("TLAS build"),
        });
    encoder.build_acceleration_structures(iter::empty(), [&as_ctx.tlas]);
    ctx.queue.submit([encoder.finish()]);
    ctx.device.poll(PollType::wait_indefinitely()).unwrap();

    run_ray_query(ctx, &as_ctx,
    "
    enable wgpu_ray_query;

    @group(0) @binding(0)
    var acc_struct: acceleration_structure;

    @group(0) @binding(1)
    var<storage, read_write> out: u32;

    fn near(f: f32, desired: f32, max_delta: f32) -> bool {
        let delta = f - desired;

        return (delta >= -max_delta) && (delta <= max_delta);
    }

    @compute
    @workgroup_size(1)
    fn main() {
        // Along positive z from x = 10, which should hit the moved triangle.
        var rq_1: ray_query;

        rayQueryInitialize(&rq_1, acc_struct, RayDesc(0u, 0xFFu, 0.001, 100000.0, vec3f(10.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0)));
        while rayQueryProceed(&rq_1) {
            rayQueryConfirmIntersection(&rq_1);
        }
        let intersection_1 = rayQueryGetCommittedIntersection(&rq_1);
        let intersection_1_valid = intersection_1.kind == 1 && near(intersection_1.t, 1.0, 1.0e-5f);

        // Along positive z from the origin, where the triangle no longer is.
        var rq_2: ray_query;

        rayQueryInitialize(&rq_2, acc_struct, RayDesc(0u, 0xFFu, 0.001, 100000.0, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0)));
        while rayQueryProceed(&rq_2) {
            rayQueryConfirmIntersection(&rq_2);
        }
        let intersection_2_valid = rayQueryGetCommittedIntersection(&rq_2).kind == 0;

        out = u32(intersection_1_valid && intersection_2_valid);
    }
    "
    );
}
