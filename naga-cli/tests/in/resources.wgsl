override scale: f32 = 1.0;
@group(0) @binding(0) var<uniform> u: vec4<f32>;
@group(0) @binding(1) var<storage, read> s: array<f32>;
@fragment fn main() -> @location(0) vec4<f32> {
    return u * scale + vec4<f32>(s[0], 0.0, 0.0, 0.0);
}
