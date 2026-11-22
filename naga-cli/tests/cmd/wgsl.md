## --wgsl-explicit-types

```console
$ naga tests/in/explicit-types.wgsl - --output-kind wgsl
@group(0) @binding(0)
var<storage, read_write> o: u32;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) i: u32) {
    let x = (i + 1u);
    o = x;
    return;
}

$ naga --wgsl-explicit-types tests/in/explicit-types.wgsl - --output-kind wgsl
@group(0) @binding(0)
var<storage, read_write> o: u32;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) i: u32) {
    let x: u32 = (i + 1u);
    o = x;
    return;
}

$ naga tests/in/explicit-types.wgsl - --config-json '{"output_kind": "wgsl", "wgsl_explicit_types": true}'
@group(0) @binding(0)
var<storage, read_write> o: u32;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) i: u32) {
    let x: u32 = (i + 1u);
    o = x;
    return;
}

```

## --compact-keep-unused

```console
$ naga --compact tests/in/unused.wgsl - --output-kind wgsl
fn double(x: f32) -> f32 {
    return (x * 2f);
}

@compute @workgroup_size(1, 1, 1)
fn main() {
    let _e1 = double(1f);
    return;
}

$ naga --compact --compact-keep-unused tests/in/unused.wgsl - --output-kind wgsl
fn double(x: f32) -> f32 {
    return (x * 2f);
}

fn unused() {
    return;
}

@compute @workgroup_size(1, 1, 1)
fn main() {
    let _e1 = double(1f);
    return;
}

```
