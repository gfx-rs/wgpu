@vertex fn main(@builtin(view_index) v: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(v));
}
