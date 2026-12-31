//! Tests of [`wgpu::RenderPipeline`] and related.

use wgpu_test::{fail, valid};

#[test]
fn reject_fragment_shader_output_over_max_color_attachments() {
    let (device, _queue) = wgpu::Device::noop(&Default::default());

    // NOTE: Vertex shader is a boring quad. The fragment shader is the interesting part.
    let source = format!(
        "\
@vertex
fn vert(@builtin(vertex_index) vertex_index : u32) -> @builtin(position) vec4f {{
    var pos = array<vec2f, 3>(
        vec2(0.0, 0.5),
        vec2(-0.5, -0.5),
        vec2(0.5, -0.5)
    );
    return vec4f(pos[vertex_index], 0.0, 1.0);
}}

@fragment
fn frag() -> @location({}) vec4f {{
    return vec4(1.0, 0.0, 0.0, 1.0);
}}
",
        device.limits().max_color_attachments
    );

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let module = &module;

    fail(
        &device,
        || {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                layout: None,
                label: None,
                vertex: wgpu::VertexState {
                    module,
                    entry_point: None,
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: None,
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: Default::default(),
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        },
        Some(concat!(
            "Location[8] Float32x4 interpolated as Some(Perspective) ",
            "with sampling Some(Center)'s index exceeds the `max_color_attachments` limit (8)"
        )),
    );
}

/// A fragment shader may output an `f16` value to a color target whose sample
/// type is `float`, even when the format's components are 32-bit. The WebGPU
/// spec only requires the output's scalar *kind* (floating-point) to match the
/// format's sample type, not its bit width.
#[test]
fn accept_f16_fragment_output_to_f32_target() {
    let (device, _queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::SHADER_F16,
        ..Default::default()
    });

    // NOTE: Vertex shader is a boring quad. The fragment shader is the interesting part.
    let source = "\
enable f16;

@vertex
fn vert(@builtin(vertex_index) vertex_index : u32) -> @builtin(position) vec4f {
    var pos = array<vec2f, 3>(
        vec2(0.0, 0.5),
        vec2(-0.5, -0.5),
        vec2(0.5, -0.5)
    );
    return vec4f(pos[vertex_index], 0.0, 1.0);
}

@fragment
fn frag() -> @location(0) vec4h {
    return vec4h(1.0h, 0.0h, 0.0h, 1.0h);
}
";

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let module = &module;

    valid(&device, || {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            layout: None,
            label: None,
            vertex: wgpu::VertexState {
                module,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: Default::default(),
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    });
}

/// More vertex buffers than `wgpu-core` can ever hold must be reported as a
/// validation error, not panic in the `wgpu` wrapper.
#[test]
fn reject_vertex_buffers_over_max_vertex_buffers() {
    let (device, _queue) = wgpu::Device::noop(&Default::default());

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "@vertex fn vert() -> @builtin(position) vec4f { return vec4f(); }".into(),
        ),
    });

    fail(
        &device,
        || {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                layout: None,
                label: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: None,
                    compilation_options: Default::default(),
                    buffers: &[const { None }; 17],
                },
                fragment: None,
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        },
        Some("The number of vertex buffers 17 exceeds the limit 8"),
    );
}

/// Creates a render pipeline with a single vertex buffer, for testing vertex
/// buffer layout validation.
fn create_pipeline_with_vertex_buffer(
    device: &wgpu::Device,
    layout: wgpu::VertexBufferLayout<'_>,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "\
@vertex
fn vert(@location(0) pos: vec2f) -> @builtin(position) vec4f {
    return vec4f(pos, 0.0, 1.0);
}
"
            .into(),
        ),
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        layout: None,
        label: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: None,
            compilation_options: Default::default(),
            buffers: &[Some(layout)],
        },
        fragment: None,
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// A vertex attribute whose `offset + format.size()` overflows `u64` must be
/// reported as a validation error, not panic.
#[test]
fn reject_vertex_attribute_offset_overflow() {
    let (device, _queue) = wgpu::Device::noop(&Default::default());

    fail(
        &device,
        || {
            create_pipeline_with_vertex_buffer(
                &device,
                wgpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: u64::MAX,
                        shader_location: 0,
                    }],
                },
            )
        },
        Some("Vertex attribute at location 0 has invalid offset 18446744073709551615"),
    );
}

/// Strides that don't fit in `u32` must be reported in full.
#[test]
fn reject_vertex_strides_over_u32_max() {
    let (device, _queue) = wgpu::Device::noop(&Default::default());

    fail(
        &device,
        || {
            create_pipeline_with_vertex_buffer(
                &device,
                wgpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 1 << 32,
                        shader_location: 0,
                    }],
                },
            )
        },
        Some("Vertex attribute at location 0 stride 4294967304 exceeds the limit 8"),
    );

    fail(
        &device,
        || {
            create_pipeline_with_vertex_buffer(
                &device,
                wgpu::VertexBufferLayout {
                    array_stride: 1 << 32,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 0,
                        shader_location: 0,
                    }],
                },
            )
        },
        Some("Vertex buffer 0 stride 4294967296 exceeds the limit 2048"),
    );
}
