use wgpu::*;
use wgpu_test::{fail, valid};

const RAY_GENERATION_SHADER: &str = "
enable wgpu_ray_tracing_pipeline;

var<ray_payload> payload: u32;

@group(0) @binding(0)
var<storage, read_write> count: atomic<u32>;

@ray_generation
fn gen() {
    atomicAdd(&count, 1u);
}
";

const MISS_SHADER: &str = "
enable wgpu_ray_tracing_pipeline;

var<incoming_ray_payload> payload: u32;

@miss
@incoming_payload(payload)
fn miss() {}
";

/// A device, a ray tracing pipeline, and a bind group for group 0 of the pipeline.
struct Setup {
    device: Device,
    // Command encoders need the queue.
    _queue: Queue,
    pipeline: RayTracingPipeline,
    bind_group: BindGroup,
}

impl Setup {
    fn new(features: Features) -> Self {
        let (device, queue) = Device::noop(&DeviceDescriptor {
            required_features: features,
            required_limits: Limits::defaults()
                .using_minimum_supported_acceleration_structure_values()
                .using_minimum_supported_ray_tracing_pipeline_values(),
            // SAFETY: the noop backend does not execute anything.
            experimental_features: unsafe { ExperimentalFeatures::enabled() },
            ..Default::default()
        });

        let ray_generation = device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(RAY_GENERATION_SHADER.into()),
        });
        let miss = device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(MISS_SHADER.into()),
        });
        let pipeline = device.create_ray_tracing_pipeline(&RayTracingPipelineDescriptor {
            label: None,
            layout: None,
            ray_generation: RayTracingStage {
                module: &ray_generation,
                entry_point: None,
                compilation_options: Default::default(),
            },
            miss: RayTracingStage {
                module: &miss,
                entry_point: None,
                compilation_options: Default::default(),
            },
            intersections: &[],
            max_recursion_depth: 1,
            cache: None,
        });

        let bind_group = Self::bind_group(&device, &pipeline, BufferUsages::STORAGE).0;

        Self {
            device,
            _queue: queue,
            pipeline,
            bind_group,
        }
    }

    /// Creates a bind group for group 0 of `pipeline`, and the buffer that it binds.
    fn bind_group(
        device: &Device,
        pipeline: &RayTracingPipeline,
        usage: BufferUsages,
    ) -> (BindGroup, Buffer) {
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("bound buffer"),
            size: 16,
            usage,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        (bind_group, buffer)
    }

    fn buffer(&self, usage: BufferUsages) -> Buffer {
        self.device.create_buffer(&BufferDescriptor {
            label: Some("indirect buffer"),
            size: 16,
            usage,
            mapped_at_creation: false,
        })
    }

    /// Records one indirect trace rays call.
    fn trace(&self, bind_group: &BindGroup, buffer: &Buffer, offset: u64) -> CommandBuffer {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_ray_tracing_pass(&RayTracingPassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.trace_rays_indirect(buffer, offset);
        }
        encoder.finish()
    }
}

const INDIRECT_FEATURES: Features = Features::EXPERIMENTAL_RAY_TRACING_PIPELINES
    .union(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES_INDIRECT);

#[test]
fn valid_call() {
    let setup = Setup::new(INDIRECT_FEATURES);
    let buffer = setup.buffer(BufferUsages::INDIRECT);

    valid(&setup.device, || setup.trace(&setup.bind_group, &buffer, 4));
}

#[test]
fn requires_feature() {
    let setup = Setup::new(Features::EXPERIMENTAL_RAY_TRACING_PIPELINES);
    let buffer = setup.buffer(BufferUsages::INDIRECT);

    fail(
        &setup.device,
        || setup.trace(&setup.bind_group, &buffer, 0),
        Some("EXPERIMENTAL_RAY_TRACING_PIPELINES_INDIRECT"),
    );
}

#[test]
fn requires_indirect_usage() {
    let setup = Setup::new(INDIRECT_FEATURES);
    let buffer = setup.buffer(BufferUsages::STORAGE);

    fail(
        &setup.device,
        || setup.trace(&setup.bind_group, &buffer, 0),
        Some("do not contain required usage flags BufferUsages { buffer_usages_webgpu: BufferUsagesWebGPU(INDIRECT)"),
    );
}

#[test]
fn offset_must_be_multiple_of_4() {
    let setup = Setup::new(INDIRECT_FEATURES);
    let buffer = setup.buffer(BufferUsages::INDIRECT);

    fail(
        &setup.device,
        || setup.trace(&setup.bind_group, &buffer, 2),
        Some("Indirect buffer offset 2 is not a multiple of 4"),
    );
}

#[test]
fn arguments_must_be_in_buffer() {
    let setup = Setup::new(INDIRECT_FEATURES);
    let buffer = setup.buffer(BufferUsages::INDIRECT);

    fail(
        &setup.device,
        || setup.trace(&setup.bind_group, &buffer, 8),
        Some("Indirect buffer uses bytes 8..20 which overruns indirect buffer of size 16"),
    );
    // The end of the arguments does not fit in a `u64`.
    fail(
        &setup.device,
        || setup.trace(&setup.bind_group, &buffer, u64::MAX - 3),
        Some("overruns indirect buffer of size 16"),
    );
}

#[test]
fn buffer_must_not_be_destroyed() {
    let setup = Setup::new(INDIRECT_FEATURES);
    let buffer = setup.buffer(BufferUsages::INDIRECT);

    buffer.destroy();

    fail(
        &setup.device,
        || setup.trace(&setup.bind_group, &buffer, 0),
        Some("Buffer with 'indirect buffer' label has been destroyed"),
    );
}

/// The trace must not write the buffer that it reads its arguments from.
#[test]
fn buffer_must_not_be_bound_writable() {
    let setup = Setup::new(INDIRECT_FEATURES);
    let (bind_group, buffer) = Setup::bind_group(
        &setup.device,
        &setup.pipeline,
        BufferUsages::STORAGE | BufferUsages::INDIRECT,
    );

    fail(
        &setup.device,
        || setup.trace(&bind_group, &buffer, 0),
        Some("Attempted to use Buffer with 'bound buffer' label with"),
    );
}
