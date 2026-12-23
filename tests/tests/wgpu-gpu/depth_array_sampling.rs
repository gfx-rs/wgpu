//! Reads every layer of a depth array texture in a shader, through a view of
//! the whole texture. On the Intel Iris Plus 655, Metal texture views of such
//! a texture return layer 0's depth for every layer that was only cleared.

use wgpu::util::DeviceExt;
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
    TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        DEPTH_ARRAY_LAYERS_AFTER_CLEAR,
        DEPTH_ARRAY_LAYERS_AFTER_CLEAR_PARTIAL_VIEW,
    ]);
}

#[apply(gpu_test!)]
static DEPTH_ARRAY_LAYERS_AFTER_CLEAR: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .downlevel_flags(wgpu::DownlevelFlags::COMPUTE_SHADERS)
            .limits(wgpu::Limits::downlevel_defaults()),
    )
    .run_async(|ctx| depth_array_layers_after_clear(ctx, 0));

/// The same through a view that leaves out layer 0, which wgpu-hal cannot
/// replace with the texture itself.
#[apply(gpu_test!)]
static DEPTH_ARRAY_LAYERS_AFTER_CLEAR_PARTIAL_VIEW: GpuTestConfiguration =
    GpuTestConfiguration::new()
        .parameters(
            TestParameters::default()
                .downlevel_flags(wgpu::DownlevelFlags::COMPUTE_SHADERS)
                .limits(wgpu::Limits::downlevel_defaults())
                // https://github.com/gfx-rs/wgpu/issues/11382
                .expect_fail(FailureCase::backend_adapter(wgpu::Backends::METAL, "Intel"))
                // The GL backend can't bind a view that starts past layer 0.
                .expect_fail(FailureCase::backend(wgpu::Backends::GL)),
        )
        .run_async(|ctx| depth_array_layers_after_clear(ctx, 1));

const LAYERS: u32 = 3;

async fn depth_array_layers_after_clear(ctx: TestingContext, first_layer: u32) {
    let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: LAYERS,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    for layer in 0..LAYERS {
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        });
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(depth_of(layer)),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }

    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "
                @group(0) @binding(0) var layers: texture_2d_array<f32>;
                @group(0) @binding(1) var<storage, read_write> output: array<f32>;

                @compute @workgroup_size(1)
                fn main() {
                    for (var layer = 0u; layer < textureNumLayers(layers); layer++) {
                        output[layer] = textureLoad(layers, vec2u(), layer, 0).x;
                    }
                }
                "
                .into(),
            ),
        });
    // Depth textures bind as unfilterable float textures, which GLSL can read with
    // `textureLoad`, unlike `texture_depth_2d_array`.
    let bind_group_layout = ctx
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
    let pipeline_layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let output = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[-1.0_f32; LAYERS as usize]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&texture.create_view(
                    &wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2Array),
                        base_array_layer: first_layer,
                        ..Default::default()
                    },
                )),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: output.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output.size());
    ctx.queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| ());
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    let data = slice.get_mapped_range().unwrap();
    let depths: &[f32] = bytemuck::cast_slice(&data);
    let mut expected: Vec<f32> = (first_layer..LAYERS).map(depth_of).collect();
    expected.resize(LAYERS as usize, -1.0);
    assert_eq!(depths, expected);
}

/// A depth that a 32-bit float holds exactly.
fn depth_of(layer: u32) -> f32 {
    (layer + 1) as f32 / 8.0
}
