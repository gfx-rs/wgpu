enable f16;

struct Values {
    s32: f32,
    v32: vec4<f32>,
    s16: f16,
    v16: vec4<f16>,
}

@group(0) @binding(0) var<storage, read_write> data: Values;

@compute @workgroup_size(1)
fn main() {
    data.s32 = asinh(data.s32) + acosh(data.s32);
    data.v32 = asinh(data.v32) + acosh(data.v32);
    data.s16 = asinh(data.s16) + acosh(data.s16);
    data.v16 = asinh(data.v16) + acosh(data.v16);
}
