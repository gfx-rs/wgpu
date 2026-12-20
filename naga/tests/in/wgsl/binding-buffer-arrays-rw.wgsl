// Binding arrays of read-only storage, read-write storage and uniform buffers,
// indexed with uniform, constant and non-uniform indices, including atomics and
// `arrayLength` through an array element.
enable wgpu_binding_array;

struct Input {
    values: array<u32>,
}

struct Output {
    counter: atomic<u32>,
    flags: atomic<i32>,
    values: array<u32>,
}

struct Params {
    scale: u32,
    bias: u32,
    offsets: vec4<u32>,
}

struct UniformIndex {
    index: u32,
}

@group(0) @binding(0)
var<storage, read> inputs: binding_array<Input, 4>;
@group(0) @binding(1)
var<storage, read_write> outputs: binding_array<Output, 3>;
@group(0) @binding(2)
var<uniform> params: binding_array<Params, 4>;
@group(0) @binding(3)
var<uniform> uni: UniformIndex;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let uniform_index = uni.index;
    let src = gid.x % 4u;
    let dst = gid.x % 3u;

    // Loads and `arrayLength` through a non-uniform element.
    let in_len = arrayLength(&inputs[src].values);
    var v = inputs[src].values[gid.x % in_len];
    v += inputs[uniform_index].values[0];
    v += inputs[3].values[1];

    // Uniform buffer array, whole struct and member loads.
    let p = params[src];
    v = v * p.scale + p.bias;
    v += params[uniform_index].offsets.y;
    v += params[0].offsets[gid.x % 4u];

    // Stores through a non-uniform element.
    let out_len = arrayLength(&outputs[dst].values);
    outputs[dst].values[gid.x % out_len] = v;
    outputs[uniform_index].values[gid.x % out_len] = in_len;

    // Atomics through a non-uniform element.
    atomicAdd(&outputs[dst].counter, 1u);
    atomicStore(&outputs[2].counter, 7u);
    let old = atomicExchange(&outputs[dst].counter, 0u);
    let cmp = atomicCompareExchangeWeak(&outputs[dst].counter, old, old + 1u);
    let flag = atomicMax(&outputs[dst].flags, i32(v));
    outputs[dst].values[gid.x % out_len] = atomicLoad(&outputs[dst].counter) + cmp.old_value + u32(flag);
}
