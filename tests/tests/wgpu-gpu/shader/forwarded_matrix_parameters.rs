//! Functions that pass their matrix parameters on to other functions. Adreno
//! 5xx's shader compiler crashed creating such pipelines.

use wgpu::{util::DeviceExt, DownlevelFlags, Limits};
use wgpu_test::{
    apply, gpu_test, image::ReadbackBuffers, GpuTestConfiguration, TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<wgpu_test::GpuTestInitializer>) {
    vec.extend([
        FORWARDED_MATRIX_PARAMETERS_COMPUTE,
        FORWARDED_MATRIX_PARAMETERS_FRAGMENT,
    ]);
}

const HELPERS: &str = r#"
@group(0) @binding(0) var<uniform> m4: mat4x4f;

fn leaf(m: mat4x4f, n: mat3x3f, p: vec3f) -> vec4f {
    return m * vec4f(n * p, 1.0);
}

fn middle(m: mat4x4f, n: mat3x3f, p: vec3f) -> vec4f {
    var sum = vec4f(0.0);
    for (var i = 0; i < 2; i++) {
        sum += leaf(m, n, p);
    }
    return sum;
}

fn top(m: mat4x4f, n: mat3x3f, p: vec3f) -> vec4f {
    return middle(m, n, p) + leaf(m, n, p);
}

fn evaluate() -> vec4f {
    // Adreno misreads columns indexed directly on a uniform matrix.
    let m = m4;
    let n = mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz);
    // 3 * (m * (n * p, 1)) with p = (1, 1, 1).
    return top(m, n, vec3f(1.0)) / 3.0;
}
"#;

// Scales and translates to land each channel at a distinct value in [0, 1].
const MATRIX: [f32; 16] = [
    0.1, 0.0, 0.0, 0.0, //
    0.0, 0.2, 0.0, 0.0, //
    0.0, 0.0, 0.3, 0.0, //
    0.0, 0.1, 0.2, 0.25, //
];

fn expected() -> [f32; 4] {
    // n * (1, 1, 1) = (0.1, 0.2, 0.3), then m4 * (0.1, 0.2, 0.3, 1).
    let v = [0.1, 0.2, 0.3, 1.0];
    let mut out = [0.0; 4];
    for (row, out) in out.iter_mut().enumerate() {
        for (col, v) in v.iter().enumerate() {
            *out += MATRIX[col * 4 + row] * v;
        }
    }
    out
}

fn matrix_buffer(ctx: &TestingContext) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("matrix"),
            contents: bytemuck::cast_slice(&MATRIX),
            usage: wgpu::BufferUsages::UNIFORM,
        })
}

#[apply(gpu_test!)]
static FORWARDED_MATRIX_PARAMETERS_COMPUTE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(DownlevelFlags::COMPUTE_SHADERS)
            .limits(Limits::downlevel_defaults()),
    )
    .run_async(|ctx| async move {
        let source = format!(
            "{HELPERS}
            @group(0) @binding(1) var<storage, read_write> out: vec4f;
            @compute @workgroup_size(1)
            fn main() {{ out = evaluate(); }}"
        );
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let matrix = matrix_buffer(&ctx);
        let out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: matrix.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out.as_entire_binding(),
                },
            ],
        });

        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, 16);
        ctx.queue.submit([encoder.finish()]);

        readback.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        let got: [f32; 4] =
            bytemuck::pod_read_unaligned(&readback.slice(..).get_mapped_range().unwrap());
        let want = expected();
        assert!(
            got.iter()
                .zip(want)
                .all(|(got, want)| (got - want).abs() < 1e-5),
            "got {got:?}, want {want:?}"
        );
    });

#[apply(gpu_test!)]
static FORWARDED_MATRIX_PARAMETERS_FRAGMENT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().limits(Limits::downlevel_webgl2_defaults()))
    .run_async(|ctx| async move {
        let source = format!(
            "{HELPERS}
            @vertex
            fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {{
                let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
                return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
            }}
            @fragment
            fn fs_main() -> @location(0) vec4f {{ return evaluate(); }}"
        );
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let pipeline = ctx
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache: None,
            });

        let matrix = matrix_buffer(&ctx);
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: matrix.as_entire_binding(),
            }],
        });
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
            mapped_at_creation: false,
        });
        let view = texture.create_view(&Default::default());
        let readback = ReadbackBuffers::new(&ctx.device, &texture);

        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations::default(),
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        readback.copy_from(&ctx.device, &mut encoder, &texture);
        ctx.queue.submit([encoder.finish()]);

        let want = expected().map(|c| (c * 255.0).round() as u8);
        readback.assert_buffer_contents(&ctx, &want).await;
    });
