enable f16;

struct Values {
    v4h: vec4<f16>,
    v2h: vec2<f16>,
    h: f16,
    v4f: vec4<f32>,
}

@group(0) @binding(0) var<uniform> input: Values;
@group(0) @binding(1) var<storage, read_write> output: Values;

@compute @workgroup_size(1)
fn main() {
    output.v4h = saturate(input.v4h);
    output.v2h = saturate(input.v2h);
    output.h = saturate(input.h);
    output.v4f = saturate(input.v4f);
}
