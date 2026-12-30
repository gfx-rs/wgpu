struct type_3 {
    @size(16) inner: f32,
}

struct type_5 {
    @size(16) inner: u32,
}

struct Input {
    nested: array<array<type_3, 3>, 2>,
    last: f32,
}

struct Output {
    constructed: array<type_3, 3>,
    runtime: array<type_5>,
}

var<private> global: vec3<u32>;
@group(0) @binding(0)
var<uniform> input: Input;
@group(0) @binding(1)
var<storage, read_write> output: Output;

fn main_1() {
    let _e6 = global[0u];
    let _e10 = input.nested[1u][_e6].inner;
    let _e12 = input.last;
    let _e15 = input.nested[0u];
    output.constructed = array<type_3, 3>(type_3(_e10), type_3(_e12), type_3(_e15[2].inner));
    output.runtime[_e6].inner = arrayLength((&output.runtime));
    return;
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) param: vec3<u32>) {
    global = param;
    main_1();
}
