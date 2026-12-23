use wgpu::util::DeviceExt;
use wgpu_test::{apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.push(SAMPLE_COMPARE_UNIFORM_COORDINATE);
}

const SHADER: &str = r#"
struct U {
    coord: vec2f,
    refs: vec2f,
}

@group(0) @binding(0) var t: texture_depth_2d;
@group(0) @binding(1) var ta: texture_depth_2d_array;
@group(0) @binding(2) var s: sampler_comparison;
@group(0) @binding(3) var<uniform> u: U;
@group(0) @binding(4) var<storage, read_write> out: array<f32, 10>;

@compute @workgroup_size(1)
fn main() {
    out[0] = textureSampleCompareLevel(t, s, u.coord, 0.5);
    out[1] = textureSampleCompareLevel(t, s, u.coord, 0.1);
    out[2] = textureSampleCompareLevel(t, s, vec2f(0.5), 0.5);
    out[3] = textureSampleCompareLevel(t, s, vec2f(0.5), 0.1);
    out[4] = textureSampleCompareLevel(t, s, u.coord, u.refs.x);
    out[5] = textureSampleCompareLevel(t, s, u.coord, u.refs.y);
    out[6] = textureSampleCompareLevel(t, s, u.coord, 0.5, vec2i(1, 0));
    out[7] = textureSampleCompareLevel(t, s, u.coord, 0.1, vec2i(1, 0));
    out[8] = textureSampleCompareLevel(ta, s, u.coord, 0, 0.5);
    out[9] = textureSampleCompareLevel(ta, s, u.coord, 0, 0.1);
}
"#;

/// Depth comparisons whose coordinate is a constant or comes from a uniform
/// buffer must still use the depth reference.
#[apply(gpu_test!)]
static SAMPLE_COMPARE_UNIFORM_COORDINATE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits())
    .run_async(|ctx| async move {
        let size = wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        };
        // One texture per view dimension: compatibility mode binds each texture with one.
        let view = |dimension| {
            ctx.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: Some(dimension),
                })
                .create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(dimension),
                    ..Default::default()
                })
        };
        let view_2d = view(wgpu::TextureViewDimension::D2);
        let view_array = view(wgpu::TextureViewDimension::D2Array);
        let sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::Less),
            ..Default::default()
        });
        let uniforms = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&[0.5f32, 0.5, 0.5, 0.1]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let out_size = 10 * 4;
        let out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: out_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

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
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view_2d),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view_array),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out.as_entire_binding(),
                },
            ],
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for view in [&view_2d, &view_array] {
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.25),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, out_size);
        ctx.queue.submit([encoder.finish()]);

        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, Result::unwrap);
        ctx.async_poll(wgpu::PollType::wait_indefinitely())
            .await
            .unwrap();
        let data = readback.slice(..).get_mapped_range().unwrap();
        let result: &[f32] = bytemuck::cast_slice(&data);
        assert_eq!(result, &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    });
