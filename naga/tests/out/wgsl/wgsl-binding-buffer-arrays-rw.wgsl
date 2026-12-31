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
var<storage> inputs: binding_array<Input, 4>;
@group(0) @binding(1)
var<storage, read_write> outputs: binding_array<Output, 3>;
@group(0) @binding(2)
var<uniform> params: binding_array<Params, 4>;
@group(0) @binding(3)
var<uniform> uni: UniformIndex;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var v: u32;

    let uniform_index = uni.index;
    let src = (gid.x % 4u);
    let dst = (gid.x % 3u);
    let in_len = arrayLength((&inputs[src].values));
    let _e20 = inputs[src].values[(gid.x % in_len)];
    v = _e20;
    let _e22 = v;
    let _e27 = inputs[uniform_index].values[0];
    v = (_e22 + _e27);
    let _e29 = v;
    let _e34 = inputs[3].values[1];
    v = (_e29 + _e34);
    let p = params[src];
    let _e39 = v;
    v = ((_e39 * p.scale) + p.bias);
    let _e44 = v;
    let _e49 = params[uniform_index].offsets.y;
    v = (_e44 + _e49);
    let _e51 = v;
    let _e59 = params[0].offsets[(gid.x % 4u)];
    v = (_e51 + _e59);
    let out_len = arrayLength((&outputs[dst].values));
    let _e71 = v;
    outputs[dst].values[(gid.x % out_len)] = _e71;
    outputs[uniform_index].values[(gid.x % out_len)] = in_len;
    let _e82 = atomicAdd((&outputs[dst].counter), 1u);
    atomicStore((&outputs[2].counter), 7u);
    let _e91 = atomicExchange((&outputs[dst].counter), 0u);
    let _e97 = atomicCompareExchangeWeak((&outputs[dst].counter), _e91, (_e91 + 1u));
    let _e101 = v;
    let _e103 = atomicMax((&outputs[dst].flags), i32(_e101));
    let _e113 = atomicLoad((&outputs[dst].counter));
    outputs[dst].values[(gid.x % out_len)] = ((_e113 + _e97.old_value) + u32(_e103));
    return;
}
