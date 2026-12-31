struct Input {
    m4: mat4x3<f32>,
    m2: mat2x3<f32>,
    wide: mat3x4<f32>,
    i: u32,
}

@group(0) @binding(0)
var<storage> input: Input;

@group(0) @binding(1)
var<storage, read_write> output: array<f32>;

var<private> global: mat3x3<f32>;

fn column(m: mat4x3<f32>, i: u32) -> vec3<f32> {
    return m[i];
}

@compute @workgroup_size(1)
fn main() {
    let i = input.i;

    // A local value.
    let value = input.m4;
    output[0] = value[i].y;

    // A local variable, read and stored to.
    var variable = input.m2;
    variable[i] = variable[i] + vec3(1.0);
    variable[i].x = variable[i].z;
    output[1] = variable[i].x;

    // A private global.
    global[i] = vec3(2.0);
    output[2] = global[i].z;

    output[3] = column(value, i).x;

    // These are not affected: a column read from the buffer, a constant
    // index, and a matrix whose columns are not `vec3`.
    output[4] = input.m4[i].x;
    output[5] = value[1].x;
    let wide = input.wide;
    output[6] = wide[i].w;
}
