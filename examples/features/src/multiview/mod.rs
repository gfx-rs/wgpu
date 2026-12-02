//! Renders a rotating cube from two eye positions using multiview, so each draw call covers
//! both eyes, as a VR renderer would. Each eye is rendered to its own layer of an array texture,
//! then both layers are shown side by side in the window. Pass `msaa` to enable multisampling.
//!
//! A strip on the floor runs straight ahead from between the eyes. Each eye sees it toward the
//! inside of its view, which shows that each eye is displayed on its own side.

use std::{f32::consts, num::NonZero, ops::Range};

use bytemuck::{Pod, Zeroable};
use web_time::Instant;
use wgpu::util::DeviceExt;

const VIEW_MASK: u32 = 0b11;
const VIEW_COUNT: u32 = 2;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const INTERPUPILLARY_DISTANCE: f32 = 0.3;
const ROTATION_SPEED: f32 = 0.5;
const CUBE_CENTER: glam::Vec3 = glam::Vec3::new(0.0, 0.0, 1.25);
const HEAD: glam::Vec3 = glam::Vec3::new(2.1, -7.0, 5.45);
const FLOOR_STRIP_LENGTH: f32 = 20.0;
const FAR_PLANE: f32 = 50.0;
const FLOOR_STRIP_WIDTH: f32 = 0.04;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    _pos: [f32; 4],
    _color: [f32; 3],
}

fn vertex(pos: [i8; 3], color: [f32; 3]) -> Vertex {
    Vertex {
        _pos: [pos[0] as f32, pos[1] as f32, pos[2] as f32, 1.0],
        _color: color,
    }
}

fn create_vertices() -> (Vec<Vertex>, Vec<u16>) {
    // Each face's corners are all different colors, and so are the three faces meeting at each
    // cube corner, so the gradients show every face's shape.
    const RED: [f32; 3] = [1.0, 0.25, 0.25];
    const GREEN: [f32; 3] = [0.25, 1.0, 0.25];
    const BLUE: [f32; 3] = [0.35, 0.45, 1.0];
    const YELLOW: [f32; 3] = [1.0, 0.9, 0.25];

    let vertex_data = [
        // top (0, 0, 1)
        vertex([-1, -1, 1], RED),
        vertex([1, -1, 1], BLUE),
        vertex([1, 1, 1], YELLOW),
        vertex([-1, 1, 1], GREEN),
        // bottom (0, 0, -1)
        vertex([-1, 1, -1], GREEN),
        vertex([1, 1, -1], YELLOW),
        vertex([1, -1, -1], BLUE),
        vertex([-1, -1, -1], RED),
        // right (1, 0, 0)
        vertex([1, -1, -1], GREEN),
        vertex([1, 1, -1], BLUE),
        vertex([1, 1, 1], RED),
        vertex([1, -1, 1], YELLOW),
        // left (-1, 0, 0)
        vertex([-1, -1, 1], YELLOW),
        vertex([-1, 1, 1], RED),
        vertex([-1, 1, -1], BLUE),
        vertex([-1, -1, -1], GREEN),
        // front (0, 1, 0)
        vertex([1, 1, -1], RED),
        vertex([-1, 1, -1], YELLOW),
        vertex([-1, 1, 1], BLUE),
        vertex([1, 1, 1], GREEN),
        // back (0, -1, 0)
        vertex([1, -1, 1], GREEN),
        vertex([-1, -1, 1], BLUE),
        vertex([-1, -1, -1], YELLOW),
        vertex([1, -1, -1], RED),
    ];

    let index_data: &[u16] = &[
        0, 1, 2, 2, 3, 0, // top
        4, 5, 6, 6, 7, 4, // bottom
        8, 9, 10, 10, 11, 8, // right
        12, 13, 14, 14, 15, 12, // left
        16, 17, 18, 18, 19, 16, // front
        20, 21, 22, 22, 23, 20, // back
    ];

    (vertex_data.to_vec(), index_data.to_vec())
}

/// A strip on the floor from directly below the head, pointing straight ahead. The corners are
/// counter-clockwise seen from above.
fn create_floor_strip() -> [Vertex; 4] {
    const BLACK: [f32; 3] = [0.0, 0.0, 0.0];
    let ahead = (CUBE_CENTER - HEAD).with_z(0.0).normalize();
    let half_width = ahead.cross(glam::Vec3::Z) * (FLOOR_STRIP_WIDTH / 2.0);
    let start = HEAD.with_z(0.0);
    let end = start + ahead * FLOOR_STRIP_LENGTH;
    [
        start - half_width,
        start + half_width,
        end + half_width,
        end - half_width,
    ]
    .map(|p| Vertex {
        _pos: p.extend(1.0).to_array(),
        _color: BLACK,
    })
}

fn max_sample_count(flags: wgpu::TextureFormatFeatureFlags) -> u32 {
    if flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X16) {
        16
    } else if flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X8) {
        8
    } else if flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4) {
        4
    } else if flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X2) {
        2
    } else {
        1
    }
}

struct EyeTargets {
    msaa_view: Option<wgpu::TextureView>,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    present_bind_group: wgpu::BindGroup,
    aspect_ratio: f32,
}

impl EyeTargets {
    fn new(
        config: &wgpu::SurfaceConfiguration,
        device: &wgpu::Device,
        present_layout: &wgpu::BindGroupLayout,
        sample_count: u32,
    ) -> Self {
        let size = wgpu::Extent3d {
            width: (config.width / 2).max(1),
            height: config.height.max(1),
            depth_or_array_layers: VIEW_COUNT,
        };
        let array_view_desc = wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        };

        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Eye Color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: config.view_formats[0],
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color.create_view(&array_view_desc);

        let msaa_view = (sample_count > 1).then(|| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("Eye Color Multisampled"),
                    size,
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format: config.view_formats[0],
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&array_view_desc)
        });

        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Eye Depth"),
            size,
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&array_view_desc);

        let present_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Present"),
            layout: present_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&color_view),
            }],
        });

        Self {
            msaa_view,
            color_view,
            depth_view,
            present_bind_group,
            aspect_ratio: size.width as f32 / size.height as f32,
        }
    }

    fn eye_view_projections(&self) -> [glam::Mat4; VIEW_COUNT as usize] {
        let projection =
            glam::Mat4::perspective_rh(consts::FRAC_PI_4, self.aspect_ratio, 1.0, FAR_PLANE);
        let right = (CUBE_CENTER - HEAD).cross(glam::Vec3::Z).normalize();

        [-0.5, 0.5].map(|side| {
            // Both eyes look in the same direction, as they do in a headset.
            let offset = right * (side * INTERPUPILLARY_DISTANCE);
            let view = glam::Mat4::look_at_rh(HEAD + offset, CUBE_CENTER + offset, glam::Vec3::Z);
            projection * view
        })
    }
}

pub struct Example<const MSAA: bool> {
    sample_count: u32,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    cube_indices: Range<u32>,
    floor_indices: Range<u32>,
    view_proj_buf: wgpu::Buffer,
    view_proj_bind_group: wgpu::BindGroup,
    cube_model_buf: wgpu::Buffer,
    cube_model_bind_group: wgpu::BindGroup,
    floor_model_bind_group: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
    present_pipeline: wgpu::RenderPipeline,
    present_layout: wgpu::BindGroupLayout,
    eyes: EyeTargets,
    start_time: Option<Instant>,
}

impl<const MSAA: bool> crate::framework::Example for Example<MSAA> {
    fn init(
        config: &wgpu::SurfaceConfiguration,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
    ) -> Self {
        let sample_count = if MSAA {
            let color_flags = adapter
                .get_texture_format_features(config.view_formats[0])
                .flags;
            let depth_flags = adapter.get_texture_format_features(DEPTH_FORMAT).flags;
            max_sample_count(color_flags & depth_flags)
        } else {
            1
        };
        log::info!("Using sample count {sample_count}");

        let (mut vertex_data, mut index_data) = create_vertices();
        let cube_indices = 0..index_data.len() as u32;
        let floor_base = vertex_data.len() as u16;
        vertex_data.extend(create_floor_strip());
        index_data.extend([0, 1, 2, 2, 3, 0].map(|i| floor_base + i));
        let floor_indices = cube_indices.end..index_data.len() as u32;

        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Vertex Buffer"),
            contents: bytemuck::cast_slice(&vertex_data),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Index Buffer"),
            contents: bytemuck::cast_slice(&index_data),
            usage: wgpu::BufferUsages::INDEX,
        });

        let view_proj_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Eye View Projections"),
            size: size_of::<[glam::Mat4; VIEW_COUNT as usize]>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cube_model_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Cube Model"),
            size: size_of::<glam::Mat4>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let floor_model_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Floor Model"),
            contents: bytemuck::bytes_of(&glam::Mat4::IDENTITY),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Scene"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x3],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(config.view_formats[0].into())],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview_mask: NonZero::new(VIEW_MASK),
            cache: None,
        });

        let uniform_bind_group = |label, group, buffer: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipeline.get_bind_group_layout(group),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            })
        };
        let view_proj_bind_group = uniform_bind_group("Eye View Projections", 0, &view_proj_buf);
        let cube_model_bind_group = uniform_bind_group("Cube Model", 1, &cube_model_buf);
        let floor_model_bind_group = uniform_bind_group("Floor Model", 1, &floor_model_buf);

        let present_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Present"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_present"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_present"),
                compilation_options: Default::default(),
                targets: &[Some(config.view_formats[0].into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let present_layout = present_pipeline.get_bind_group_layout(0);

        let eyes = EyeTargets::new(config, device, &present_layout, sample_count);

        Self {
            sample_count,
            vertex_buf,
            index_buf,
            cube_indices,
            floor_indices,
            view_proj_buf,
            view_proj_bind_group,
            cube_model_buf,
            cube_model_bind_group,
            floor_model_bind_group,
            pipeline,
            present_pipeline,
            present_layout,
            eyes,
            start_time: None,
        }
    }

    fn optional_features() -> wgpu::Features {
        if MSAA {
            wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
        } else {
            wgpu::Features::empty()
        }
    }

    fn required_features() -> wgpu::Features {
        if MSAA {
            wgpu::Features::MULTIVIEW | wgpu::Features::MULTISAMPLE_ARRAY
        } else {
            wgpu::Features::MULTIVIEW
        }
    }

    fn required_limits() -> wgpu::Limits {
        wgpu::Limits {
            max_multiview_view_count: VIEW_COUNT,
            ..Default::default()
        }
    }

    fn resize(
        &mut self,
        config: &wgpu::SurfaceConfiguration,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
    ) {
        self.eyes = EyeTargets::new(config, device, &self.present_layout, self.sample_count);
    }

    fn update(&mut self, _event: winit::event::WindowEvent) {}

    fn render(&mut self, view: &wgpu::TextureView, device: &wgpu::Device, queue: &wgpu::Queue) {
        let start_time = *self.start_time.get_or_insert_with(Instant::now);
        let angle = start_time.elapsed().as_secs_f32() * ROTATION_SPEED;
        queue.write_buffer(
            &self.view_proj_buf,
            0,
            bytemuck::cast_slice(&self.eyes.eye_view_projections()),
        );
        queue.write_buffer(
            &self.cube_model_buf,
            0,
            bytemuck::bytes_of(
                &(glam::Mat4::from_translation(CUBE_CENTER) * glam::Mat4::from_rotation_z(angle)),
            ),
        );

        let (color_view, resolve_target, color_store) = match &self.eyes.msaa_view {
            Some(msaa_view) => (
                msaa_view,
                Some(&self.eyes.color_view),
                wgpu::StoreOp::Discard,
            ),
            None => (&self.eyes.color_view, None, wgpu::StoreOp::Store),
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Eyes"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.1,
                            g: 0.2,
                            b: 0.3,
                            a: 1.0,
                        }),
                        store: color_store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.eyes.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: NonZero::new(VIEW_MASK),
            });
            rpass.set_pipeline(&self.pipeline);
            rpass.set_bind_group(0, &self.view_proj_bind_group, &[]);
            rpass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint16);
            rpass.set_vertex_buffer(0, self.vertex_buf.slice(..));

            rpass.set_bind_group(1, &self.cube_model_bind_group, &[]);
            rpass.draw_indexed(self.cube_indices.clone(), 0, 0..1);

            rpass.set_bind_group(1, &self.floor_model_bind_group, &[]);
            rpass.draw_indexed(self.floor_indices.clone(), 0, 0..1);
        }
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Present"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.present_pipeline);
            rpass.set_bind_group(0, &self.eyes.present_bind_group, &[]);
            rpass.draw(0..3, 0..1);
        }

        queue.submit(Some(encoder.finish()));
    }
}

pub fn main() {
    if std::env::args().nth(2).as_deref() == Some("msaa") {
        crate::framework::run::<Example<true>>("multiview-msaa");
    } else {
        crate::framework::run::<Example<false>>("multiview");
    }
}
