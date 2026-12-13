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

#[test]
fn validate_multisample_alpha_to_coverage() {
    let (device, _queue) = wgpu::Device::noop(&Default::default());
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "struct Out { @builtin(sample_mask) mask: u32, @location(0) color: vec4f }
            struct OutTwo { @location(0) c0: vec4f, @location(1) c1: u32 }
            @vertex fn vs() -> @builtin(position) vec4f { return vec4f(); }
            @fragment fn fs() -> @location(0) vec4f { return vec4f(); }
            @fragment fn fs_mask_out() -> Out { return Out(1u, vec4f()); }
            @fragment fn fs_mask_in(@builtin(sample_mask) m: u32) -> @location(0) vec4f { _ = m; return vec4f(); }
            @fragment fn fs_two() -> OutTwo { return OutTwo(vec4f(), 0u); }"
                .into(),
        ),
    });

    let target = |f: wgpu::TextureFormat| Some(wgpu::ColorTargetState::from(f));
    let rgba8: &[_] = &[target(wgpu::TextureFormat::Rgba8Unorm)];
    let create = |frag: Option<(&str, &[Option<wgpu::ColorTargetState>])>,
                  depth_stencil: Option<wgpu::DepthStencilState>,
                  count: u32,
                  alpha_to_coverage_enabled: bool| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            layout: None,
            label: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: frag.map(|(ep, targets)| wgpu::FragmentState {
                module: &module,
                entry_point: Some(ep),
                compilation_options: Default::default(),
                targets,
            }),
            primitive: Default::default(),
            depth_stencil,
            multisample: wgpu::MultisampleState {
                count,
                alpha_to_coverage_enabled,
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        })
    };

    for (ep, a2c) in [("fs", true), ("fs_mask_out", false), ("fs_mask_in", true)] {
        valid(&device, || create(Some((ep, rgba8)), None, 4, a2c));
    }
    let rgba8_and_r8uint: &[_] = &[
        target(wgpu::TextureFormat::Rgba8Unorm),
        target(wgpu::TextureFormat::R8Uint),
    ];
    valid(&device, || {
        create(Some(("fs_two", rgba8_and_r8uint)), None, 4, true)
    });

    let depth = wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::Always),
        stencil: Default::default(),
        bias: Default::default(),
    };
    let no_t0: &[_] = &[None, target(wgpu::TextureFormat::Rgba8Unorm)];
    let uint: &[_] = &[target(wgpu::TextureFormat::Rgba8Uint)];
    let r8: &[_] = &[target(wgpu::TextureFormat::R8Unorm)];
    for (frag, ds, count, msg) in [
        (Some(("fs", rgba8)), None, 1, "count greater than 1"),
        (Some(("fs_mask_out", rgba8)), None, 4, "writes sample mask"),
        (None, Some(depth), 4, "requires a fragment stage"),
        (Some(("fs", no_t0)), None, 4, "color target 0"),
        (Some(("fs", uint)), None, 4, "is not blendable"),
        (Some(("fs", r8)), None, 4, "alpha channel"),
    ] {
        fail(&device, || create(frag, ds, count, true), Some(msg));
    }
}
