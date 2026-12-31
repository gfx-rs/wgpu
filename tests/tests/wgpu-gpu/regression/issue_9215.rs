//! A TLAS build must wait for the builds of the BLASes it references, however
//! the two are split between command encoders and submissions.
//!
//! See <https://github.com/gfx-rs/wgpu/issues/9215>.

use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu_test::{
    apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        TLAS_BUILD_IN_SAME_ENCODER,
        TLAS_BUILD_AFTER_PASS,
        TLAS_BUILD_ENCODED_BEFORE_BLAS_BUILD,
        TLAS_BUILD_IN_LATER_SUBMISSION,
    ]);
}

/// These failures are races, so build new acceleration structures a few times.
const ITERATIONS: u32 = 5;
const INSTANCES: u32 = 16;
/// Each BLAS is a unit square made of `GRID * GRID` cells of two triangles.
/// With a trivial BLAS the build can finish before anything reads it.
const GRID: u32 = 64;

const SHADER: &str = "
    enable wgpu_ray_query;

    @group(0) @binding(0) var tlas: acceleration_structure;
    @group(0) @binding(1) var<storage, read_write> hits: array<u32>;

    // Ray `i` points at the middle of instance `i`.
    @compute @workgroup_size(1)
    fn main(@builtin(global_invocation_id) id: vec3<u32>) {
        let origin = vec3<f32>(f32(id.x) * 2.0 + 0.51, 0.5, 5.0);
        var rq: ray_query;
        rayQueryInitialize(&rq, tlas,
            RayDesc(0u, 0xffu, 0.0, 100.0, origin, vec3<f32>(0.0, 0.0, -1.0)));
        while rayQueryProceed(&rq) {}
        let hit = rayQueryGetCommittedIntersection(&rq);
        hits[id.x] = select(
            0xffffffffu, hit.instance_custom_data, hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE);
    }
";

#[derive(Clone, Copy)]
enum Split {
    /// Both builds in one encoder.
    SameEncoder,
    /// Both builds in one encoder, with a compute pass between them.
    Pass,
    /// The TLAS encoder is recorded first, but submitted second.
    EncodedInReverse,
    /// Two submissions.
    Submission,
}

async fn build_and_trace(ctx: TestingContext, split: Split) {
    let cell = 1.0 / GRID as f32;
    let mut vertices: Vec<[f32; 3]> = Vec::new();
    for y in 0..GRID {
        for x in 0..GRID {
            let [x0, y0] = [x as f32 * cell, y as f32 * cell];
            let [x1, y1] = [x0 + cell, y0 + cell];
            vertices.extend([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0]]);
            vertices.extend([[x0, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]]);
        }
    }
    let vertex_buffer = ctx.device.create_buffer_init(&BufferInitDescriptor {
        label: Some("vertices"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::BLAS_INPUT,
    });
    let size = wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: vertices.len() as u32,
        index_format: None,
        index_count: None,
        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    };

    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: None,
            compilation_options: Default::default(),
            cache: None,
        });

    let hits_size = u64::from(INSTANCES) * 4;
    let hits = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hits"),
        size: hits_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    for iteration in 0..ITERATIONS {
        let blases: Vec<_> = (0..INSTANCES)
            .map(|_| {
                ctx.device.create_blas(
                    &wgpu::CreateBlasDescriptor {
                        label: None,
                        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                    },
                    wgpu::BlasGeometrySizeDescriptors::Triangles {
                        descriptors: vec![size.clone()],
                    },
                )
            })
            .collect();
        let mut tlas = ctx.device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: None,
            max_instances: INSTANCES,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        for (i, blas) in blases.iter().enumerate() {
            let x = i as f32 * 2.0;
            tlas[i] = Some(wgpu::TlasInstance::new(
                blas,
                [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                i as u32,
                0xff,
                0,
                wgpu::AccelerationStructureInstanceFlags::empty(),
            ));
        }
        let entries: Vec<_> = blases
            .iter()
            .map(|blas| wgpu::BlasBuildEntry {
                blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                    wgpu::BlasTriangleGeometry {
                        size: &size,
                        vertex_buffer: &vertex_buffer,
                        first_vertex: 0,
                        vertex_stride: 12,
                        index_buffer: None,
                        first_index: None,
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    },
                ]),
            })
            .collect();

        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tlas.as_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: hits.as_entire_binding(),
                },
            ],
        });
        let read_back = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read back"),
            size: hits_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let new_encoder = || ctx.device.create_command_encoder(&Default::default());
        let build_blases = |encoder: &mut wgpu::CommandEncoder| {
            encoder.build_acceleration_structures(&entries, []);
        };
        let build_tlas_and_trace = |encoder: &mut wgpu::CommandEncoder| {
            encoder.build_acceleration_structures([], [&tlas]);
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(INSTANCES, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&hits, 0, &read_back, 0, hits_size);
        };

        match split {
            Split::SameEncoder | Split::Pass => {
                let mut encoder = new_encoder();
                build_blases(&mut encoder);
                if matches!(split, Split::Pass) {
                    encoder.begin_compute_pass(&Default::default());
                }
                build_tlas_and_trace(&mut encoder);
                ctx.queue.submit([encoder.finish()]);
            }
            Split::EncodedInReverse => {
                let mut second = new_encoder();
                build_tlas_and_trace(&mut second);
                let second = second.finish();
                let mut first = new_encoder();
                build_blases(&mut first);
                ctx.queue.submit([first.finish(), second]);
            }
            Split::Submission => {
                let mut encoder = new_encoder();
                build_blases(&mut encoder);
                ctx.queue.submit([encoder.finish()]);
                let mut encoder = new_encoder();
                build_tlas_and_trace(&mut encoder);
                ctx.queue.submit([encoder.finish()]);
            }
        }

        let slice = read_back.slice(..);
        slice.map_async(wgpu::MapMode::Read, Result::unwrap);
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        let view = slice.get_mapped_range().unwrap();
        let expected: Vec<u32> = (0..INSTANCES).collect();
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(&view),
            expected,
            "rays missed their instance in iteration {iteration}"
        );
    }
}

fn parameters() -> TestParameters {
    TestParameters::default()
        .test_features_limits()
        .limits(wgpu::Limits::default().using_minimum_supported_acceleration_structure_values())
        .features(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
}

#[apply(gpu_test!)]
static TLAS_BUILD_IN_SAME_ENCODER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_async(|ctx| build_and_trace(ctx, Split::SameEncoder));

#[apply(gpu_test!)]
static TLAS_BUILD_AFTER_PASS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_async(|ctx| build_and_trace(ctx, Split::Pass));

#[apply(gpu_test!)]
static TLAS_BUILD_ENCODED_BEFORE_BLAS_BUILD: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_async(|ctx| build_and_trace(ctx, Split::EncodedInReverse));

#[apply(gpu_test!)]
static TLAS_BUILD_IN_LATER_SUBMISSION: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_async(|ctx| build_and_trace(ctx, Split::Submission));
