// Runtime-sized array lengths read from push constants (`spv::Options::buffer_sizes`),
// with and without an immediate variable, written one entry point at a time.

struct A {
    scale: vec4<f32>,
}

struct B {
    bias: vec2<f32>,
}

var<immediate> a: A;
var<immediate> b: B;

@group(0) @binding(0) var<storage> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(1)
fn no_immediates() {
    output[0] = f32(arrayLength(&input) + arrayLength(&output));
}

@compute @workgroup_size(1)
fn uses_a() {
    output[0] = a.scale.x * f32(arrayLength(&input));
}

@compute @workgroup_size(1)
fn uses_b() {
    output[0] = b.bias.y + f32(arrayLength(&output));
}
