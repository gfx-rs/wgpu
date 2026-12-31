// The element struct of a buffer binding array is decorated with `Block` in
// SPIR-V, once, even when several binding arrays share it, and also for
// binding arrays of uniform buffers.
enable wgpu_binding_array;

struct Shared {
    a: u32,
    b: u32,
}

struct Params {
    scale: vec4<u32>,
}

@group(0) @binding(0)
var<storage, read> inputs: binding_array<Shared, 2>;
@group(0) @binding(1)
var<storage, read_write> outputs: binding_array<Shared, 2>;
@group(0) @binding(2)
var<uniform> params: binding_array<Params, 2>;

@compute @workgroup_size(1)
fn main(@builtin(workgroup_id) id: vec3<u32>) {
    let i = id.x % 2u;
    let input = inputs[i];
    outputs[i] = Shared(input.a * params[i].scale.x, input.b * params[1].scale.y);
}
