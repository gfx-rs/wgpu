//! Validation tests for the draw/dispatch-time check of late-sized buffer bindings
//! (bindings whose layout entry has no `min_binding_size`).

use wgpu::*;
use wgpu_test::{fail, valid};

const SHADER_SIZE: u64 = 64;
const SMALL_SIZE: u64 = 16;
const EXPECTED_ERROR: &str = "is bound with size 16 where the shader expects 64";

const COMPUTE_SHADER: &str = "
    struct Data { a: array<vec4<u32>, 4> }

    @group(0) @binding(0)
    var<storage, read_write> data: Data;

    @compute @workgroup_size(1)
    fn main() {
        data.a[0] = vec4<u32>(1u);
    }
";

const RENDER_SHADER: &str = "
    struct Data { a: array<vec4<u32>, 4> }

    @group(0) @binding(0)
    var<storage, read> data: Data;

    @vertex
    fn vs() -> @builtin(position) vec4<f32> {
        return vec4<f32>(f32(data.a[0].x));
    }

    @fragment
    fn fs() -> @location(0) vec4<f32> {
        return vec4<f32>(1.0);
    }
";

#[derive(Clone, Copy, Debug)]
enum Op {
    Pipeline,
    Group,
    Clear,
}

use Op::*;

#[derive(Clone, Copy, Debug)]
enum Kind {
    Compute,
    Render,
    Bundle,
}

const SEQUENCES: &[&[Op]] = &[
    &[Pipeline, Group],
    &[Group, Pipeline],
    &[Pipeline, Clear, Group],
    &[Pipeline, Group, Clear, Group],
    &[Group, Clear, Pipeline, Group],
    &[Pipeline, Clear, Clear, Group],
];

fn check(device: &Device, expected_error: Option<&str>, finish: impl FnOnce()) {
    match expected_error {
        Some(msg) => fail(device, finish, Some(msg)),
        None => valid(device, finish),
    }
}

fn run(kind: Kind, ops: &[Op], buffer_size: u64, expected_error: Option<&str>) {
    let (device, queue) = Device::noop(&Default::default());

    let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: if matches!(kind, Kind::Compute) {
                ShaderStages::COMPUTE
            } else {
                ShaderStages::VERTEX
            },
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage {
                    read_only: !matches!(kind, Kind::Compute),
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let buffer = device.create_buffer(&BufferDescriptor {
        label: None,
        size: buffer_size,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });

    let compute_pipeline = matches!(kind, Kind::Compute).then(|| {
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(COMPUTE_SHADER.into()),
        });
        device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    });
    let render_pipeline = (!matches!(kind, Kind::Compute)).then(|| {
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(RENDER_SHADER.into()),
        });
        device.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: Some(&layout),
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(TextureFormat::Rgba8Unorm.into())],
            }),
            multiview_mask: None,
            cache: None,
        })
    });

    match kind {
        Kind::Compute => {
            let pipeline = compute_pipeline.as_ref().unwrap();
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                for op in ops {
                    match op {
                        Pipeline => pass.set_pipeline(pipeline),
                        Group => pass.set_bind_group(0, &bind_group, &[]),
                        Clear => pass.set_bind_group(0, None, &[]),
                    }
                }
                pass.dispatch_workgroups(1, 1, 1);
            }
            check(&device, expected_error, || {
                let _ = encoder.finish();
            });
        }
        Kind::Render => {
            let pipeline = render_pipeline.as_ref().unwrap();
            let target = device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
                mapped_at_creation: false,
            });
            let view = target.create_view(&Default::default());
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Default::default(),
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                for op in ops {
                    match op {
                        Pipeline => pass.set_pipeline(pipeline),
                        Group => pass.set_bind_group(0, &bind_group, &[]),
                        Clear => pass.set_bind_group(0, None, &[]),
                    }
                }
                pass.draw(0..3, 0..1);
            }
            check(&device, expected_error, || {
                let _ = encoder.finish();
            });
            queue.submit([]);
        }
        Kind::Bundle => {
            let pipeline = render_pipeline.as_ref().unwrap();
            let mut bundle = device.create_render_bundle_encoder(&RenderBundleEncoderDescriptor {
                color_formats: &[Some(TextureFormat::Rgba8Unorm)],
                sample_count: 1,
                ..Default::default()
            });
            for op in ops {
                match op {
                    Pipeline => bundle.set_pipeline(pipeline),
                    Group => bundle.set_bind_group(0, &bind_group, &[]),
                    Clear => bundle.set_bind_group(0, None, &[]),
                }
            }
            bundle.draw(0..3, 0..1);
            check(&device, expected_error, || {
                let _ = bundle.finish(&Default::default());
            });
        }
    }
}

const KINDS: [Kind; 3] = [Kind::Compute, Kind::Render, Kind::Bundle];

#[test]
fn undersized_binding_is_rejected() {
    for kind in KINDS {
        for ops in SEQUENCES {
            eprintln!("{kind:?} {ops:?}");
            run(kind, ops, SMALL_SIZE, Some(EXPECTED_ERROR));
        }
    }
}

#[test]
fn large_enough_binding_is_accepted() {
    for kind in KINDS {
        for ops in SEQUENCES {
            eprintln!("{kind:?} {ops:?}");
            run(kind, ops, SHADER_SIZE, None);
        }
    }
}
