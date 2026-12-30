use std::num::NonZeroU64;

use wgpu::util::{DeviceExt as _, RenderEncoder};
use wgpu::*;
use wgpu_test::{
    apply, gpu_test, image::ReadbackBuffers, FailureCase, GpuTestConfiguration, GpuTestInitializer,
    TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        PARTIAL_UPDATE,
        RENDER_PASS_TEST,
        NESTED_STRUCT,
        BEYOND_LAYOUT_SIZE,
        LARGER_LAYOUT_AFTER_DRAW,
        PIPELINE_SWITCH_COMPUTE,
        PIPELINE_SWITCH_RENDER,
        EXPLICIT_LAYOUT,
        TIGHT_LAYOUT_RENDER,
        LAYOUT_SEQUENCE,
        MULTI_DRAW_INDIRECT_LARGE,
        MESH_STAGES,
    ]);
}

const TARGET_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

/// A storage buffer at `@group(0) @binding(0)` that shaders write and tests read back.
struct Output {
    bind_group_layout: BindGroupLayout,
    bind_group: BindGroup,
    buffer: Buffer,
}

impl Output {
    fn new(ctx: &TestingContext, visibility: ShaderStages, size: BufferAddress) -> Self {
        let bind_group_layout = ctx
            .device
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: None,
                entries: &[BindGroupLayoutEntry {
                    binding: 0,
                    visibility,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size),
                    },
                    count: None,
                }],
            });
        let buffer = ctx.device.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bind_group = ctx.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        Self {
            bind_group_layout,
            bind_group,
            buffer,
        }
    }

    /// Submits `encoder` and returns the contents of the buffer.
    async fn read<T: bytemuck::Pod>(
        &self,
        ctx: &TestingContext,
        mut encoder: CommandEncoder,
    ) -> Vec<T> {
        let readback = ctx.device.create_buffer(&BufferDescriptor {
            label: None,
            size: self.buffer.size(),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &readback, 0, self.buffer.size());
        ctx.queue.submit([encoder.finish()]);

        readback.slice(..).map_async(MapMode::Read, |_| ());
        ctx.async_poll(PollType::wait_indefinitely()).await.unwrap();

        let data = readback.slice(..).get_mapped_range().unwrap();
        bytemuck::cast_slice::<u8, T>(&data).to_vec()
    }
}

fn create_pipeline_layout(
    ctx: &TestingContext,
    bind_group_layouts: &[Option<&BindGroupLayout>],
    immediate_size: u32,
) -> PipelineLayout {
    ctx.device
        .create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts,
            immediate_size,
        })
}

/// Creates a pipeline with the only compute entry point of `module`.
fn create_compute_pipeline(
    ctx: &TestingContext,
    module: &ShaderModule,
    layout: &PipelineLayout,
) -> ComputePipeline {
    ctx.device
        .create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: Some(layout),
            module,
            entry_point: None,
            compilation_options: Default::default(),
            cache: None,
        })
}

/// Creates a pipeline that draws points with the only vertex entry point of `module`.
fn create_point_pipeline(
    ctx: &TestingContext,
    module: &ShaderModule,
    layout: &PipelineLayout,
    fs_entry_point: &str,
    format: TextureFormat,
) -> RenderPipeline {
    ctx.device
        .create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: Some(layout),
            vertex: VertexState {
                module,
                entry_point: None,
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module,
                entry_point: Some(fs_entry_point),
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::PointList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
}

/// Creates a 1x1 render target.
fn create_target(ctx: &TestingContext) -> TextureView {
    create_readable_target(ctx, 1, TARGET_FORMAT).1
}

fn begin_render_pass<'a>(encoder: &'a mut CommandEncoder, view: &TextureView) -> RenderPass<'a> {
    encoder.begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[Some(RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(Color::default()),
                store: StoreOp::Store,
            },
        })],
        ..Default::default()
    })
}

fn create_bundle_encoder(ctx: &TestingContext) -> RenderBundleEncoder<'_> {
    ctx.device
        .create_render_bundle_encoder(&RenderBundleEncoderDescriptor {
            color_formats: &[Some(TARGET_FORMAT)],
            sample_count: 1,
            ..Default::default()
        })
}

fn create_command_encoder(ctx: &TestingContext) -> CommandEncoder {
    ctx.device
        .create_command_encoder(&CommandEncoderDescriptor::default())
}

fn create_wgsl_module(ctx: &TestingContext, source: &str) -> ShaderModule {
    ctx.device.create_shader_module(ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl(source.into()),
    })
}

/// We want to test that partial updates to immediates work as expected.
///
/// As such, we dispatch two compute passes, one which writes the values
/// before a partial update, and one which writes the values after the partial update.
///
/// If the update code is working correctly, the values not written to by the second update
/// will remain unchanged.
#[apply(gpu_test!)]
static PARTIAL_UPDATE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(wgpu::Features::IMMEDIATES)
            .limits(wgpu::Limits {
                max_immediate_size: 32,
                ..Limits::downlevel_defaults()
            }),
    )
    .run_async(partial_update_test);

const SHADER: &str = r#"
    struct Pc {
        offset: u32,
        vector: vec4f,
    }

    var<immediate> pc: Pc;

    @group(0) @binding(0)
    var<storage, read_write> output: array<vec4f>;

    @compute @workgroup_size(1)
    fn main() {
        output[pc.offset] = pc.vector;
    }
"#;

async fn partial_update_test(ctx: TestingContext) {
    let module = create_wgsl_module(&ctx, SHADER);
    let output = Output::new(&ctx, ShaderStages::COMPUTE, 32);
    let layout = create_pipeline_layout(&ctx, &[Some(&output.bind_group_layout)], 32);
    let pipeline = create_compute_pipeline(&ctx, &module, &layout);

    let mut encoder = create_command_encoder(&ctx);
    {
        let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &output.bind_group, &[]);

        // -- Dispatch 0 --

        // Dispatch number
        cpass.set_immediates(0, bytemuck::bytes_of(&[0_u32]));
        // Update the whole vector.
        cpass.set_immediates(16, bytemuck::bytes_of(&[1.0_f32, 2.0, 3.0, 4.0]));
        cpass.dispatch_workgroups(1, 1, 1);

        // -- Dispatch 1 --

        // Dispatch number
        cpass.set_immediates(0, bytemuck::bytes_of(&[1_u32]));
        // Update just the y component of the vector.
        cpass.set_immediates(20, bytemuck::bytes_of(&[5.0_f32]));
        cpass.dispatch_workgroups(1, 1, 1);
    }

    let floats = output.read::<f32>(&ctx, encoder).await;

    // first 4 floats the initial value
    // second 4 floats the first update
    assert_eq!(floats, [1.0, 2.0, 3.0, 4.0, 1.0, 5.0, 3.0, 4.0]);
}

#[apply(gpu_test!)]
static RENDER_PASS_TEST: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::IMMEDIATES | Features::VERTEX_WRITABLE_STORAGE)
            .limits(wgpu::Limits {
                max_immediate_size: 64,
                ..Limits::downlevel_defaults()
            }),
    )
    .run_async(move |ctx| async move {
        for use_render_bundle in [false, true] {
            render_pass_test(&ctx, use_render_bundle).await;
        }
    });

// This shader simply  moves the values from vector_constants and immediates into the
// result buffer.  It expects to be called 4 times (with vector_index in 0..4) with its
// topology being PointList, so that each vertex shader call leads to exactly one fragment
// call.
const SHADER2: &str = "
    const POSITION: vec4f = vec4f(0, 0, 0, 1);

    struct ImmediateData {
        vertex_constants: vec4i,
        fragment_constants: vec4i,
    }

    var<immediate> immediates: ImmediateData;

    @group(0) @binding(0) var<storage, read_write> result: array<i32, 8>;

    struct VertexOutput {
        @builtin(position) position: vec4f,
        @location(0) @interpolate(flat) index: u32,
    }

    @vertex fn vertex(
        @builtin(vertex_index) ix: u32,
    ) -> VertexOutput {
        result[ix] = immediates.vertex_constants[ix];
        return VertexOutput(POSITION, ix);
    }

    @fragment fn fragment(
        @location(0) @interpolate(flat) ix: u32,
     ) -> @location(0) vec4f {
        result[ix + 4u] = immediates.fragment_constants[ix];
        return vec4f();
    }
";

async fn render_pass_test(ctx: &TestingContext, use_render_bundle: bool) {
    // We need an output texture, even though we're not ever going to look at it.
    let view = create_target(ctx);
    let module = create_wgsl_module(ctx, SHADER2);
    let output = Output::new(ctx, ShaderStages::VERTEX_FRAGMENT, 32);
    let layout = create_pipeline_layout(ctx, &[Some(&output.bind_group_layout)], 32);
    let pipeline = create_point_pipeline(ctx, &module, &layout, "fragment", TARGET_FORMAT);

    let data: Vec<i32> = (0..8).map(|i| (i * i) - 1).collect();

    fn do_encoding<'a>(
        encoder: &mut dyn RenderEncoder<'a>,
        pipeline: &'a RenderPipeline,
        bind_group: &'a BindGroup,
        data: &'a Vec<i32>,
    ) {
        let data_as_u8: &[u8] = bytemuck::cast_slice(data.as_slice());
        encoder.set_pipeline(pipeline);
        encoder.set_immediates(0, data_as_u8);
        encoder.set_bind_group(0, Some(bind_group), &[]);
        encoder.draw(0..4, 0..1);
    }

    let mut encoder = create_command_encoder(ctx);
    {
        let mut render_pass = begin_render_pass(&mut encoder, &view);
        if use_render_bundle {
            // Execute the commands in a render_bundle_encoder.
            let mut render_bundle_encoder = create_bundle_encoder(ctx);
            do_encoding(
                &mut render_bundle_encoder,
                &pipeline,
                &output.bind_group,
                &data,
            );
            let render_bundle = render_bundle_encoder.finish(&RenderBundleDescriptor::default());
            render_pass.execute_bundles([&render_bundle]);
        } else {
            // Execute the commands directly.
            do_encoding(&mut render_pass, &pipeline, &output.bind_group, &data);
        }
    }
    let result = output.read::<i32>(ctx, encoder).await;
    assert_eq!(&result, &data);
}

/// Immediates have the same layout as storage buffers, so a struct-typed member is not
/// aligned to 16 bytes: `inner` below lives at offset 4, directly after `x`.
///
/// Backends that read immediates through a constant buffer have to take this into account,
/// since for example HLSL starts every nested struct on a new 16-byte register.
#[apply(gpu_test!)]
static NESTED_STRUCT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::IMMEDIATES)
            .limits(Limits {
                max_immediate_size: 16,
                ..Limits::downlevel_defaults()
            }),
    )
    .run_async(nested_struct_test);

const NESTED_STRUCT_SHADER: &str = r#"
    struct Inner { a: u32, b: u32 }
    struct Data { x: u32, inner: Inner, y: u32 }

    var<immediate> data: Data;

    @group(0) @binding(0)
    var<storage, read_write> output: array<u32, 4>;

    @compute @workgroup_size(1)
    fn main() {
        output[0] = data.x;
        output[1] = data.inner.a;
        output[2] = data.inner.b;
        output[3] = data.y;
    }
"#;

async fn nested_struct_test(ctx: TestingContext) {
    let module = create_wgsl_module(&ctx, NESTED_STRUCT_SHADER);
    let output = Output::new(&ctx, ShaderStages::COMPUTE, 16);
    let layout = create_pipeline_layout(&ctx, &[Some(&output.bind_group_layout)], 16);
    let pipeline = create_compute_pipeline(&ctx, &module, &layout);

    let mut encoder = create_command_encoder(&ctx);
    {
        let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &output.bind_group, &[]);
        // `Data { x: 0, inner: Inner { a: 1, b: 2 }, y: 3 }`
        cpass.set_immediates(0, bytemuck::bytes_of(&[0_u32, 1, 2, 3]));
        cpass.dispatch_workgroups(1, 1, 1);
    }
    assert_eq!(output.read::<u32>(&ctx, encoder).await, [0, 1, 2, 3]);
}

/// Shader for tests that write more immediates than a pipeline layout holds.
///
/// `fs_write` copies the immediates to `output`. The other entry points use nothing.
const LAYOUT_SIZE_SHADER: &str = r#"
    var<immediate> data: vec2u;

    @group(0) @binding(0)
    var<storage, read_write> output: vec4u;

    @compute @workgroup_size(1)
    fn cs_main() {}

    @vertex
    fn vs_main() -> @builtin(position) vec4f {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    @fragment
    fn fs_empty() -> @location(0) vec4f {
        return vec4f();
    }

    @fragment
    fn fs_write() -> @location(0) vec4f {
        output = vec4u(data, 3, 4);
        return vec4f();
    }
"#;

/// `set_immediates` is limited by `max_immediate_size`, not by the pipeline layout.
///
/// Write immediates that are empty or larger than the pipeline layout immediate size,
/// including layouts with no immediates, then dispatch and draw.
#[apply(gpu_test!)]
static BEYOND_LAYOUT_SIZE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::IMMEDIATES)
            .limits(Limits {
                max_immediate_size: 16,
                ..Limits::downlevel_defaults()
            }),
    )
    .run_async(beyond_layout_size_test);

async fn beyond_layout_size_test(ctx: TestingContext) {
    let module = create_wgsl_module(&ctx, LAYOUT_SIZE_SHADER);
    let view = create_target(&ctx);
    let data = [0_u8; 16];

    for immediate_size in [0, 4] {
        let layout = create_pipeline_layout(&ctx, &[], immediate_size);
        let compute_pipeline = create_compute_pipeline(&ctx, &module, &layout);
        let render_pipeline =
            create_point_pipeline(&ctx, &module, &layout, "fs_empty", TARGET_FORMAT);

        for data in [&data[..0], &data[..]] {
            let mut bundle_encoder = create_bundle_encoder(&ctx);
            bundle_encoder.set_pipeline(&render_pipeline);
            bundle_encoder.set_immediates(0, data);
            bundle_encoder.draw(0..1, 0..1);
            let bundle = bundle_encoder.finish(&RenderBundleDescriptor::default());

            let mut encoder = create_command_encoder(&ctx);
            {
                let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
                cpass.set_pipeline(&compute_pipeline);
                cpass.set_immediates(0, data);
                cpass.dispatch_workgroups(1, 1, 1);
            }
            {
                let mut rpass = begin_render_pass(&mut encoder, &view);
                rpass.set_pipeline(&render_pipeline);
                rpass.set_immediates(0, data);
                rpass.draw(0..1, 0..1);
                rpass.execute_bundles([&bundle]);
            }
            ctx.queue.submit([encoder.finish()]);
        }
    }

    ctx.async_poll(PollType::wait_indefinitely()).await.unwrap();
}

/// Immediates set while a pipeline with a smaller immediate size is bound must reach a
/// later pipeline with a larger immediate size.
#[apply(gpu_test!)]
static LARGER_LAYOUT_AFTER_DRAW: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::IMMEDIATES)
            .limits(Limits {
                max_immediate_size: 8,
                ..Limits::downlevel_defaults()
            }),
    )
    .run_async(|ctx| async move {
        for use_render_bundle in [false, true] {
            larger_layout_after_draw_test(&ctx, use_render_bundle).await;
        }
    });

async fn larger_layout_after_draw_test(ctx: &TestingContext, use_render_bundle: bool) {
    let module = create_wgsl_module(ctx, LAYOUT_SIZE_SHADER);
    let view = create_target(ctx);
    let output = Output::new(ctx, ShaderStages::FRAGMENT, 16);
    let small_layout = create_pipeline_layout(ctx, &[], 4);
    let large_layout = create_pipeline_layout(ctx, &[Some(&output.bind_group_layout)], 8);
    let small_pipeline =
        create_point_pipeline(ctx, &module, &small_layout, "fs_empty", TARGET_FORMAT);
    let large_pipeline =
        create_point_pipeline(ctx, &module, &large_layout, "fs_write", TARGET_FORMAT);

    fn do_encoding<'a>(
        encoder: &mut dyn RenderEncoder<'a>,
        small_pipeline: &'a RenderPipeline,
        large_pipeline: &'a RenderPipeline,
        bind_group: &'a BindGroup,
    ) {
        encoder.set_pipeline(small_pipeline);
        encoder.set_immediates(0, bytemuck::bytes_of(&[1_u32, 2]));
        encoder.draw(0..1, 0..1);
        encoder.set_pipeline(large_pipeline);
        encoder.set_bind_group(0, Some(bind_group), &[]);
        encoder.draw(0..1, 0..1);
    }

    let mut encoder = create_command_encoder(ctx);
    {
        let mut rpass = begin_render_pass(&mut encoder, &view);
        if use_render_bundle {
            let mut bundle_encoder = create_bundle_encoder(ctx);
            do_encoding(
                &mut bundle_encoder,
                &small_pipeline,
                &large_pipeline,
                &output.bind_group,
            );
            let bundle = bundle_encoder.finish(&RenderBundleDescriptor::default());
            rpass.execute_bundles([&bundle]);
        } else {
            do_encoding(
                &mut rpass,
                &small_pipeline,
                &large_pipeline,
                &output.bind_group,
            );
        }
    }
    assert_eq!(output.read::<u32>(ctx, encoder).await, [1, 2, 3, 4]);
}

/// Immediates set before a switch to a pipeline of the same layout must reach that pipeline, also
/// when it ran before with other immediates.
#[apply(gpu_test!)]
static PIPELINE_SWITCH_COMPUTE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::IMMEDIATES)
            .downlevel_flags(DownlevelFlags::INDIRECT_EXECUTION)
            .limits(Limits {
                max_immediate_size: 4,
                ..Default::default()
            }),
    )
    .run_async(|ctx| async move {
        for indirect in [false, true] {
            pipeline_switch_compute_test(&ctx, indirect).await;
        }
    });

async fn pipeline_switch_compute_test(ctx: &TestingContext, indirect: bool) {
    let output = Output::new(ctx, ShaderStages::COMPUTE, 8);
    let layout = create_pipeline_layout(ctx, &[Some(&output.bind_group_layout)], 4);
    let pipelines = [0, 1].map(|index| {
        let module = create_wgsl_module(
            ctx,
            &format!(
                "
                var<immediate> data: u32;

                @group(0) @binding(0)
                var<storage, read_write> output: vec2u;

                @compute @workgroup_size(1)
                fn main() {{
                    output[{index}] = output[{index}] * 10 + data;
                }}
                "
            ),
        );
        create_compute_pipeline(ctx, &module, &layout)
    });

    let group_count = ctx.device.create_buffer_init(&util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&[1_u32; 3]),
        usage: BufferUsages::INDIRECT,
    });

    let mut encoder = create_command_encoder(ctx);
    {
        let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        cpass.set_bind_group(0, &output.bind_group, &[]);
        for (value, order) in [(7_u32, [0, 1]), (9, [1, 0])] {
            cpass.set_immediates(0, bytemuck::bytes_of(&value));
            for index in order {
                cpass.set_pipeline(&pipelines[index]);
                if indirect {
                    cpass.dispatch_workgroups_indirect(&group_count, 0);
                } else {
                    cpass.dispatch_workgroups(1, 1, 1);
                }
            }
        }
    }
    assert_eq!(output.read::<u32>(ctx, encoder).await, [79, 79]);
}

/// The same as [`PIPELINE_SWITCH_COMPUTE`], for draws.
#[apply(gpu_test!)]
static PIPELINE_SWITCH_RENDER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::IMMEDIATES)
            .limits(Limits {
                max_immediate_size: 4,
                ..Limits::downlevel_webgl2_defaults()
            }),
    )
    .run_async(|ctx| async move {
        for use_render_bundle in [false, true] {
            pipeline_switch_render_test(&ctx, use_render_bundle).await;
        }
    });

async fn pipeline_switch_render_test(ctx: &TestingContext, use_render_bundle: bool) {
    let module = create_wgsl_module(
        ctx,
        "
        var<immediate> data: u32;

        @vertex
        fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
            return vec4f((f32(index) + 0.5) / 2.0 - 1.0, 0.0, 0.0, 1.0);
        }

        @fragment
        fn fs_0() -> @location(0) vec4f {
            return vec4f(f32(data), 0.0, 0.0, 255.0) / 255.0;
        }

        @fragment
        fn fs_1() -> @location(0) vec4f {
            return vec4f(f32(data), 1.0, 0.0, 255.0) / 255.0;
        }
        ",
    );
    let layout = create_pipeline_layout(ctx, &[], 4);
    let pipelines = ["fs_0", "fs_1"]
        .map(|entry| create_point_pipeline(ctx, &module, &layout, entry, TARGET_FORMAT));
    let target = ctx.device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width: 4,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TARGET_FORMAT,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let readback = ReadbackBuffers::new(&ctx.device, &target);

    fn do_encoding<'a>(encoder: &mut dyn RenderEncoder<'a>, pipelines: &'a [RenderPipeline; 2]) {
        for (vertex, value, index) in [(0, 7_u32, 0), (1, 7, 1), (2, 9, 1), (3, 9, 0)] {
            if vertex % 2 == 0 {
                encoder.set_immediates(0, bytemuck::bytes_of(&value));
            }
            encoder.set_pipeline(&pipelines[index]);
            encoder.draw(vertex..vertex + 1, 0..1);
        }
    }

    let mut encoder = create_command_encoder(ctx);
    {
        let mut rpass = begin_render_pass(&mut encoder, &target.create_view(&Default::default()));
        if use_render_bundle {
            let mut bundle_encoder = create_bundle_encoder(ctx);
            do_encoding(&mut bundle_encoder, &pipelines);
            let bundle = bundle_encoder.finish(&RenderBundleDescriptor::default());
            rpass.execute_bundles([&bundle]);
        } else {
            do_encoding(&mut rpass, &pipelines);
        }
    }
    readback.copy_from(&ctx.device, &mut encoder, &target);
    ctx.queue.submit([encoder.finish()]);
    let expected = [
        [7, 0, 0, 255],
        [7, 1, 0, 255],
        [9, 1, 0, 255],
        [9, 0, 0, 255],
    ];
    readback
        .assert_buffer_contents(ctx, expected.as_flattened())
        .await;
}

/// A 32-bit component of a type, as a WGSL expression suffix and a byte offset.
type Component = (String, u32);

/// Each immediate type that needs a different upload path, with its size and its components.
fn immediate_types() -> Vec<(String, u32, Vec<Component>)> {
    let mut types = Vec::new();
    for scalar in ["f32", "i32", "u32"] {
        types.push((scalar.to_string(), 4, vec![(String::new(), 0)]));
        for size in 2..=4 {
            let components = (0..size).map(|i| (format!("[{i}]"), i * 4)).collect();
            types.push((format!("vec{size}<{scalar}>"), size * 4, components));
        }
    }
    for columns in 2..=4 {
        for rows in 2..=4_u32 {
            let stride = rows.next_power_of_two() * 4;
            let components = (0..columns)
                .flat_map(|c| (0..rows).map(move |r| (format!("[{c}][{r}]"), c * stride + r * 4)))
                .collect();
            types.push((
                format!("mat{columns}x{rows}<f32>"),
                columns * stride,
                components,
            ));
        }
    }
    types
}

/// Draws one point for each of `components` and checks that both the vertex and the fragment
/// stage read the immediate word at the offset of the component.
async fn check_components(
    ctx: &TestingContext,
    declarations: &str,
    components: &[Component],
    immediate_size: u32,
) {
    let count = components.len() as u32;
    let expressions: String = components
        .iter()
        .map(|(expression, _)| format!("bitcast<u32>({expression}), "))
        .collect();
    let module = create_wgsl_module(
        ctx,
        &format!(
            "
            {declarations}

            struct Varying {{
                @builtin(position) position: vec4f,
                @location(0) @interpolate(flat, either) index: u32,
                @location(1) @interpolate(flat, either) value: u32,
            }}

            @vertex
            fn vs_main(@builtin(vertex_index) index: u32) -> Varying {{
                var values = array<u32, {count}>({expressions});
                let x = (f32(index) + 0.5) / {count}.0 * 2.0 - 1.0;
                return Varying(vec4f(x, 0.0, 0.0, 1.0), index, values[index]);
            }}

            @fragment
            fn fs_main(in: Varying) -> @location(0) vec4u {{
                var values = array<u32, {count}>({expressions});
                return vec4u(in.value, values[in.index], 0, 0);
            }}
            "
        ),
    );
    let layout = create_pipeline_layout(ctx, &[], immediate_size);
    let format = TextureFormat::Rgba32Uint;
    let pipeline = create_point_pipeline(ctx, &module, &layout, "fs_main", format);
    let (target, view) = create_readable_target(ctx, count, format);
    let readback = ReadbackBuffers::new(&ctx.device, &target);

    // A different float in each word.
    let data: Vec<u32> = (0..immediate_size / 4)
        .map(|i| (i as f32 + 1.0).to_bits())
        .collect();

    let mut encoder = create_command_encoder(ctx);
    {
        let mut rpass = begin_render_pass(&mut encoder, &view);
        rpass.set_pipeline(&pipeline);
        rpass.set_immediates(0, bytemuck::cast_slice(&data));
        rpass.draw(0..count, 0..1);
    }
    readback.copy_from(&ctx.device, &mut encoder, &target);
    ctx.queue.submit([encoder.finish()]);

    let expected: Vec<[u32; 4]> = components
        .iter()
        .map(|&(_, offset)| data[offset as usize / 4])
        .map(|word| [word, word, 0, 0])
        .collect();
    let actual = readback.retrieve(ctx, TextureAspect::All).await;
    let actual: &[u32] = bytemuck::cast_slice(actual.all());
    assert_eq!(actual, expected.as_flattened(), "{declarations}");
}

/// Creates a `width`x1 render target that can be copied to a buffer.
fn create_readable_target(
    ctx: &TestingContext,
    width: u32,
    format: TextureFormat,
) -> (Texture, TextureView) {
    let texture = ctx.device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}

/// `@size` and `@align` change the member offsets, in the struct and in a nested struct.
#[apply(gpu_test!)]
static EXPLICIT_LAYOUT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::IMMEDIATES)
            .limits(Limits {
                max_immediate_size: 128,
                ..Limits::downlevel_webgl2_defaults()
            }),
    )
    .run_async(|ctx| async move {
        for (ty, size, components) in immediate_types() {
            let declarations = format!(
                "
                struct Inner {{ @size(8) a: u32, b: u32 }}
                struct Data {{
                    @size(16) head: u32,
                    value: {ty},
                    @align(32) inner: Inner,
                    tail: u32,
                }}
                var<immediate> data: Data;
                "
            );
            let inner = (16 + size).next_multiple_of(32);
            let mut all = vec![("data.head".to_string(), 0)];
            all.extend(
                components
                    .into_iter()
                    .map(|(suffix, offset)| (format!("data.value{suffix}"), 16 + offset)),
            );
            all.push(("data.inner.a".to_string(), inner));
            all.push(("data.inner.b".to_string(), inner + 8));
            all.push(("data.tail".to_string(), inner + 12));
            check_components(&ctx, &declarations, &all, inner + 32).await;
        }
    });

/// The immediate size of the layout is exactly 12 bytes, though a `vec3f` fills 16 bytes in MSL.
#[apply(gpu_test!)]
static TIGHT_LAYOUT_RENDER: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::IMMEDIATES)
            .limits(Limits {
                max_immediate_size: 12,
                ..Limits::downlevel_webgl2_defaults()
            }),
    )
    .run_async(|ctx| async move {
        let components = [("data.x", 0), ("data.y", 4), ("data.z", 8)]
            .map(|(expression, offset)| (expression.to_string(), offset));
        check_components(&ctx, "var<immediate> data: vec3f;", &components, 12).await;
    });

/// Writes the first `N` immediate words to `output`, for N in 0, 1, 2 and 4.
///
/// The compute entry points append. Fragment shaders of different draws have no order, so the
/// fragment entry points write to the element that the vertex index selects.
const SEQUENCE_SHADER: &str = r#"
    struct Output {
        count: atomic<u32>,
        values: array<vec4u>,
    }

    @group(0) @binding(0)
    var<storage, read_write> output: Output;

    var<immediate> data_1: u32;
    var<immediate> data_2: vec2u;
    var<immediate> data_4: vec4u;

    fn push(value: vec4u) {
        output.values[atomicAdd(&output.count, 1u)] = value;
    }

    @compute @workgroup_size(1)
    fn cs_0() { push(vec4u(99)); }
    @compute @workgroup_size(1)
    fn cs_1() { push(vec4u(data_1, 99, 99, 99)); }
    @compute @workgroup_size(1)
    fn cs_2() { push(vec4u(data_2, 99, 99)); }
    @compute @workgroup_size(1)
    fn cs_4() { push(data_4); }

    struct Varyings {
        @builtin(position) position: vec4f,
        @location(0) @interpolate(flat, either) index: u32,
    }

    @vertex
    fn vs_main(@builtin(vertex_index) index: u32) -> Varyings {
        return Varyings(vec4f(0.0, 0.0, 0.0, 1.0), index);
    }

    fn store(index: u32, value: vec4u) -> vec4f {
        atomicAdd(&output.count, 1u);
        output.values[index] = value;
        return vec4f();
    }

    @fragment
    fn fs_0(in: Varyings) -> @location(0) vec4f {
        return store(in.index, vec4u(99));
    }
    @fragment
    fn fs_1(in: Varyings) -> @location(0) vec4f {
        return store(in.index, vec4u(data_1, 99, 99, 99));
    }
    @fragment
    fn fs_2(in: Varyings) -> @location(0) vec4f {
        return store(in.index, vec4u(data_2, 99, 99));
    }
    @fragment
    fn fs_4(in: Varyings) -> @location(0) vec4f {
        return store(in.index, data_4);
    }
"#;

/// Immediates stay set when the pipeline changes to one with a different immediate size.
#[apply(gpu_test!)]
static LAYOUT_SEQUENCE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(DownlevelFlags::INDIRECT_EXECUTION)
            .features(Features::IMMEDIATES)
            .limits(Limits {
                max_immediate_size: 32,
                ..Limits::downlevel_defaults()
            }),
    )
    .run_async(layout_sequence_test);

enum Step {
    /// Sets the pipeline at this index of `SEQUENCE_PIPELINES`.
    Pipeline(usize),
    Set(u32, &'static [u32]),
    /// Dispatches or draws, and expects this output.
    Run([u32; 4]),
}

/// The number of words that the shader reads, and the immediate size of the layout.
const SEQUENCE_PIPELINES: [(u32, u32); 6] = [(0, 0), (1, 4), (2, 8), (4, 16), (0, 32), (1, 32)];

const SEQUENCE: &[Step] = &[
    Step::Set(0, &[1, 2, 3, 4]),
    Step::Pipeline(3),
    Step::Run([1, 2, 3, 4]),
    Step::Run([1, 2, 3, 4]),
    // Size 0 between two uses.
    Step::Pipeline(0),
    Step::Run([99, 99, 99, 99]),
    Step::Pipeline(3),
    Step::Run([1, 2, 3, 4]),
    // A write while the layout holds no immediates.
    Step::Pipeline(0),
    Step::Set(8, &[5]),
    Step::Run([99, 99, 99, 99]),
    Step::Pipeline(3),
    Step::Run([1, 2, 5, 4]),
    // A partial write, truncated by a smaller layout, then a larger layout.
    Step::Pipeline(1),
    Step::Set(0, &[6, 7]),
    Step::Run([6, 99, 99, 99]),
    Step::Pipeline(3),
    Step::Run([6, 7, 5, 4]),
    Step::Pipeline(2),
    Step::Run([6, 7, 99, 99]),
    // Writes past the immediates of the shader.
    Step::Set(12, &[8, 9, 10, 11, 12]),
    Step::Run([6, 7, 99, 99]),
    // A layout that is larger than the immediates of the shader.
    Step::Pipeline(4),
    Step::Run([99, 99, 99, 99]),
    Step::Pipeline(5),
    Step::Run([6, 99, 99, 99]),
    // An empty write changes nothing.
    Step::Set(32, &[]),
    Step::Pipeline(3),
    Step::Run([6, 7, 5, 8]),
];

async fn layout_sequence_test(ctx: TestingContext) {
    let module = create_wgsl_module(&ctx, SEQUENCE_SHADER);
    let view = create_target(&ctx);
    let expected: Vec<[u32; 4]> = SEQUENCE
        .iter()
        .filter_map(|step| match *step {
            Step::Run(expected) => Some(expected),
            _ => None,
        })
        .collect();
    let check = |data: Vec<u32>, label: &str| {
        let values: &[[u32; 4]] = bytemuck::cast_slice(&data[4..4 + 4 * data[0] as usize]);
        assert_eq!(values, expected, "{label}");
    };

    // Compute pass. Indirect validation runs its own pipeline with immediates before the dispatch.
    let group_count = ctx.device.create_buffer_init(&util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&[1_u32; 3]),
        usage: BufferUsages::INDIRECT,
    });
    for indirect in [false, true] {
        let output = Output::new(&ctx, ShaderStages::COMPUTE, 1024);
        let pipelines = SEQUENCE_PIPELINES.map(|(words, size)| {
            let layout = create_pipeline_layout(&ctx, &[Some(&output.bind_group_layout)], size);
            ctx.device
                .create_compute_pipeline(&ComputePipelineDescriptor {
                    label: None,
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(&format!("cs_{words}")),
                    compilation_options: Default::default(),
                    cache: None,
                })
        });
        let mut encoder = create_command_encoder(&ctx);
        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());
            cpass.set_bind_group(0, &output.bind_group, &[]);
            for step in SEQUENCE {
                match *step {
                    Step::Pipeline(i) => cpass.set_pipeline(&pipelines[i]),
                    Step::Set(offset, data) => {
                        cpass.set_immediates(offset, bytemuck::cast_slice(data))
                    }
                    Step::Run(_) if indirect => cpass.dispatch_workgroups_indirect(&group_count, 0),
                    Step::Run(_) => cpass.dispatch_workgroups(1, 1, 1),
                }
            }
        }
        check(
            output.read(&ctx, encoder).await,
            &format!("compute, indirect: {indirect}"),
        );
    }

    // Render pass and render bundle.
    fn do_encoding<'a>(
        encoder: &mut dyn RenderEncoder<'a>,
        pipelines: &'a [RenderPipeline],
        bind_group: &'a BindGroup,
    ) {
        encoder.set_bind_group(0, Some(bind_group), &[]);
        let mut index = 0;
        for step in SEQUENCE {
            match *step {
                Step::Pipeline(i) => encoder.set_pipeline(&pipelines[i]),
                Step::Set(offset, data) => {
                    encoder.set_immediates(offset, bytemuck::cast_slice(data))
                }
                Step::Run(_) => {
                    encoder.draw(index..index + 1, 0..1);
                    index += 1;
                }
            }
        }
    }
    for use_render_bundle in [false, true] {
        let output = Output::new(&ctx, ShaderStages::FRAGMENT, 1024);
        let pipelines = SEQUENCE_PIPELINES.map(|(words, size)| {
            let layout = create_pipeline_layout(&ctx, &[Some(&output.bind_group_layout)], size);
            create_point_pipeline(
                &ctx,
                &module,
                &layout,
                &format!("fs_{words}"),
                TARGET_FORMAT,
            )
        });
        let mut encoder = create_command_encoder(&ctx);
        {
            let mut rpass = begin_render_pass(&mut encoder, &view);
            if use_render_bundle {
                let mut bundle_encoder = create_bundle_encoder(&ctx);
                do_encoding(&mut bundle_encoder, &pipelines, &output.bind_group);
                let bundle = bundle_encoder.finish(&RenderBundleDescriptor::default());
                rpass.execute_bundles([&bundle]);
            } else {
                do_encoding(&mut rpass, &pipelines, &output.bind_group);
            }
        }
        let label = if use_render_bundle {
            "bundle"
        } else {
            "render"
        };
        check(output.read(&ctx, encoder).await, label);
    }
}

/// Each draw of a multi-draw reads the immediates of the pass.
///
/// The Metal backend runs multi-draws of this many draws through an indirect command buffer.
#[apply(gpu_test!)]
static MULTI_DRAW_INDIRECT_LARGE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::IMMEDIATES)
            .downlevel_flags(DownlevelFlags::INDIRECT_EXECUTION)
            .limits(Limits {
                max_immediate_size: 12,
                ..Limits::downlevel_defaults()
            })
            // https://github.com/gfx-rs/wgpu/issues/9187
            .expect_fail(FailureCase::kosmic_krisp().panic("assertion `left == right` failed")),
    )
    .run_async(|ctx| async move {
        const DRAWS: u32 = 1024;
        let module = create_wgsl_module(
            &ctx,
            "
            var<immediate> data: vec3f;

            @vertex
            fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
                return vec4f((f32(index) + 0.5) / 512.0 - 1.0, data.x - 1.0, 0.0, 1.0);
            }

            @fragment
            fn fs_main() -> @location(0) vec4f {
                return vec4f(data, 255.0) / 255.0;
            }
            ",
        );
        let layout = create_pipeline_layout(&ctx, &[], 12);
        let pipeline = create_point_pipeline(&ctx, &module, &layout, "fs_main", TARGET_FORMAT);
        let args: Vec<[u32; 4]> = (0..DRAWS).map(|i| [1, 1, i, 0]).collect();
        let indirect = ctx.device.create_buffer_init(&util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&args),
            usage: BufferUsages::INDIRECT,
        });
        let (target, view) = create_readable_target(&ctx, DRAWS, TARGET_FORMAT);
        let readback = ReadbackBuffers::new(&ctx.device, &target);

        let mut encoder = create_command_encoder(&ctx);
        {
            let mut rpass = begin_render_pass(&mut encoder, &view);
            rpass.set_pipeline(&pipeline);
            rpass.set_immediates(0, bytemuck::bytes_of(&[1.0_f32, 2.0, 3.0]));
            rpass.multi_draw_indirect(&indirect, 0, DRAWS);
        }
        readback.copy_from(&ctx.device, &mut encoder, &target);
        ctx.queue.submit([encoder.finish()]);
        let actual = readback.retrieve(&ctx, TextureAspect::All).await;
        let wrong = actual
            .all()
            .chunks(4)
            .enumerate()
            .find(|(_, pixel)| *pixel != [1, 2, 3, 255]);
        assert_eq!(wrong, None);
    });

/// The task, mesh and fragment stages all read the same immediates.
#[apply(gpu_test!)]
static MESH_STAGES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::IMMEDIATES | Features::EXPERIMENTAL_MESH_SHADER)
            .limits(
                Limits {
                    max_immediate_size: 12,
                    ..Default::default()
                }
                .using_recommended_minimum_mesh_shader_values(),
            )
            // As in `mesh_shader`, because of a driver bug.
            .skip(FailureCase::llvmpipe()),
    )
    .run_async(|ctx| async move {
        let module = create_wgsl_module(
            &ctx,
            "
            enable wgpu_mesh_shader;

            var<immediate> data: vec3f;

            struct Payload { value: f32 }
            var<task_payload> payload: Payload;

            @task @payload(payload) @workgroup_size(1)
            fn ts_main() -> @builtin(mesh_task_size) vec3u {
                payload.value = data.x;
                return vec3u(1, 1, 1);
            }

            struct Vertex {
                @builtin(position) position: vec4f,
                @location(0) color: vec2f,
            }
            struct Primitive { @builtin(triangle_indices) indices: vec3u }
            struct Mesh {
                @builtin(vertices) vertices: array<Vertex, 3>,
                @builtin(primitives) primitives: array<Primitive, 1>,
                @builtin(vertex_count) vertex_count: u32,
                @builtin(primitive_count) primitive_count: u32,
            }
            var<workgroup> mesh: Mesh;

            @mesh(mesh) @payload(payload) @workgroup_size(1)
            fn ms_main() {
                mesh.vertex_count = 3;
                mesh.primitive_count = 1;
                let color = vec2f(payload.value, data.y);
                mesh.vertices[0] = Vertex(vec4f(-1.0, -1.0, 0.0, 1.0), color);
                mesh.vertices[1] = Vertex(vec4f(3.0, -1.0, 0.0, 1.0), color);
                mesh.vertices[2] = Vertex(vec4f(-1.0, 3.0, 0.0, 1.0), color);
                mesh.primitives[0].indices = vec3u(0, 1, 2);
            }

            @fragment
            fn fs_main(in: Vertex) -> @location(0) vec4f {
                return vec4f(in.color, data.z, 255.0) / 255.0;
            }
            ",
        );
        let layout = create_pipeline_layout(&ctx, &[], 12);
        let pipeline = ctx.device.create_mesh_pipeline(&MeshPipelineDescriptor {
            label: None,
            layout: Some(&layout),
            task: Some(TaskState {
                module: &module,
                entry_point: Some("ts_main"),
                compilation_options: Default::default(),
            }),
            mesh: MeshState {
                module: &module,
                entry_point: Some("ms_main"),
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(TARGET_FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let (target, view) = create_readable_target(&ctx, 1, TARGET_FORMAT);
        let readback = ReadbackBuffers::new(&ctx.device, &target);

        let mut encoder = create_command_encoder(&ctx);
        {
            let mut rpass = begin_render_pass(&mut encoder, &view);
            rpass.set_pipeline(&pipeline);
            rpass.set_immediates(0, bytemuck::bytes_of(&[1.0_f32, 2.0, 3.0]));
            rpass.draw_mesh_tasks(1, 1, 1);
        }
        readback.copy_from(&ctx.device, &mut encoder, &target);
        ctx.queue.submit([encoder.finish()]);
        readback.assert_buffer_contents(&ctx, &[1, 2, 3, 255]).await;
    });
