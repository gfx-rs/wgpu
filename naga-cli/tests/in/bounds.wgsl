@group(0) @binding(0) var<storage, read> arr: array<f32>;
@fragment fn main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let idx = u32(pos.x);
    return vec4<f32>(arr[idx], 0.0, 0.0, 1.0);
}
