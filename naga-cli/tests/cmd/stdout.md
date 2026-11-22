## Shader output to stdout

```console
$ naga tests/in/tri.wgsl - --output-kind wgsl
@group(0) @binding(0)
var<uniform> tint: vec4<f32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i), 0f, 0f, 1f);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    let _e1 = tint;
    return _e1;
}

$ naga tests/in/compute.wgsl - --output-kind comp
#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;


void main() {
    return;
}


```

## Stdout needs an output kind

```console
$ naga tests/in/tri.wgsl -
? 1
error: writing to stdout (`-`) requires --output-kind <format>

```

## Stdout conflicts

```console
$ naga tests/in/tri.wgsl - --output-kind hlsl --dxc
? 1
error: --dxc with stdout (`-`) output requires --entry-point, since only one DXIL blob can be written to stdout

$ naga tests/in/tri.wgsl - --output-kind spv --format json
? 1
error: cannot write shader output to stdout (`-`) together with --format json (both use stdout); pass --json-out <file> to write the JSON elsewhere

```

## Stdin needs an input kind

```console
$ naga -
? 1
error: reading from stdin (`-`) requires --input-kind <wgsl|glsl|spv|spvasm|bin>

```
