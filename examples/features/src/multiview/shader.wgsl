struct VertexOutput {
    @location(0) color: vec3<f32>,
    @builtin(position) position: vec4<f32>,
};

@group(0)
@binding(0)
var<uniform> view_proj: array<mat4x4<f32>, 2>;

@group(1)
@binding(0)
var<uniform> model: mat4x4<f32>;

@vertex
fn vs_main(
    @builtin(view_index) view_index: u32,
    @location(0) position: vec4<f32>,
    @location(1) color: vec3<f32>,
) -> VertexOutput {
    var result: VertexOutput;
    result.color = color;
    result.position = view_proj[view_index] * model * position;
    return result;
}

@fragment
fn fs_main(vertex: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(vertex.color, 1.0);
}

@vertex
fn vs_present(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex_index << 1u) & 2u), f32(vertex_index & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@group(0)
@binding(0)
var eyes: texture_2d_array<f32>;

@fragment
fn fs_present(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let eye_size = textureDimensions(eyes);
    let pixel = vec2<u32>(position.xy);
    let layer = select(0u, 1u, pixel.x >= eye_size.x);
    let coord = min(vec2<u32>(pixel.x - layer * eye_size.x, pixel.y), eye_size - 1u);
    return textureLoad(eyes, coord, layer, 0);
}
