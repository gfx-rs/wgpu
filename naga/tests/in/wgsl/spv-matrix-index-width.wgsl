enable wgpu_int16;
enable wgpu_int64;

// naga passes the index to a helper function that takes a `u32`.
@group(0) @binding(0)
var<uniform> m: mat4x2<f32>;

@group(0) @binding(1)
var<storage, read_write> out: array<vec2<f32>>;

@compute @workgroup_size(4)
fn main(@builtin(local_invocation_index) idx: u32) {
    out[0] = m[u64(idx)];
    out[1] = m[i64(idx)];
    out[2] = m[u16(idx)];
    out[3] = m[i16(idx)];
}
