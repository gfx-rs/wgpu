## Validation only

```console
$ naga tests/in/frag.wgsl
Validation successful

$ naga --input-kind glsl --shader-stage frag tests/in/frag.glsl
Validation successful

$ naga --input-kind wgsl tests/in/weird.txt
Validation successful

```

## --validate bitmask

```console
$ naga tests/in/invalid-return.wgsl
? 1
error: Entry point main at Fragment is invalid
 = Entry point arguments and return values must all have bindings


$ naga --validate 0 tests/in/invalid-return.wgsl
Validation successful

$ naga --validate 63 tests/in/invalid-return.wgsl
? 1
error: Entry point main at Fragment is invalid
 = Entry point arguments and return values must all have bindings


```

## --capabilities

```console
$ naga tests/in/f16.wgsl
Validation successful

$ naga --capabilities none tests/in/f16.wgsl
? 1
error: Could not parse WGSL:
error: the `f16` extension is not supported in the current environment
  ┌─ tests/in/f16.wgsl:1:8
  │
1 │ enable f16;
  │        ^^^ unsupported enable-extension



```

## Subgroup config keys restrict the validator

```console
$ naga tests/in/subgroup.wgsl
Validation successful

$ naga tests/in/subgroup.wgsl --config-json '{"subgroup_stages": "FRAGMENT"}'
? 1
error: Entry point main at Compute is invalid
 = Uses operations forbidden at this stage


$ naga tests/in/subgroup.wgsl --config-json '{"subgroup_operations": "BALLOT"}'
? 1
error: Entry point main at Compute is invalid
  ┌─ subgroup.wgsl:3:17
  │
3 │     buf[id.x] = subgroupAdd(buf[id.x]);
  │                 ^^^^^^^^^^^ support for this operation is not present
  │
  = Subgroup operation is invalid
  = Support for subgroup operation SubgroupOperationSet(ARITHMETIC) is required


$ naga --compact tests/in/subgroup.wgsl - --output-kind wgsl
@group(0) @binding(0)
var<storage, read_write> buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let _e7 = buf[id.x];
    let _e8 = subgroupAdd(_e7);
    buf[id.x] = _e8;
    return;
}

```

## SPIR-V input with an unsupported capability

```console
$ naga tests/in/kernel.spv
[..] WARN  naga::front::spv] Unknown capability Kernel
Validation successful

$ naga --spv-in-strict-capabilities tests/in/kernel.spv
? 1
error: unsupported capability Kernel

$ naga tests/in/kernel.spv --config-json '{"spv_in": {"adjust_coordinate_space": true}}'
[..] WARN  naga::front::spv] Unknown capability Kernel
Validation successful

$ naga tests/in/kernel.spv --config-json '{"spv_in": {"strict_capabilities": true}}'
? 1
error: unsupported capability Kernel

```
