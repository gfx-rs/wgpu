## Config keys

```console
$ naga tests/in/frag.wgsl - --config-json '{"output_kind": "spvasm", "spv_out": {"force_loop_bounding": false}}'
; SPIR-V
; Version: 1.0
; Generator: rspirv
; Bound: 13
OpCapability Shader
%1 = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %8 "main" %6
OpExecutionMode %8 OriginUpperLeft
OpName %8 "main"
OpDecorate %6 Location 0
%2 = OpTypeVoid
%4 = OpTypeFloat 32
%3 = OpTypeVector %4 4
%7 = OpTypePointer Output %3
%6 = OpVariable  %7  Output
%9 = OpTypeFunction %2
%10 = OpConstant  %4  1
%11 = OpConstantComposite  %3  %10 %10 %10 %10
%8 = OpFunction  %2  None %9
%5 = OpLabel
OpBranch %12
%12 = OpLabel
OpStore %6 %11
OpReturn
OpFunctionEnd
$ naga tests/in/compute.wgsl - --config-json '{"output_kind": "spvasm", "compact": true, "spv_out": {"lang_version": [1, 3]}}'
; SPIR-V
; Version: 1.3
; Generator: rspirv
; Bound: 7
OpCapability Shader
%1 = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %4 "main"
OpExecutionMode %4 LocalSize 1 1 1
OpName %4 "main"
%2 = OpTypeVoid
%5 = OpTypeFunction %2
%4 = OpFunction  %2  None %5
%3 = OpLabel
OpBranch %6
%6 = OpLabel
OpReturn
OpFunctionEnd
$ naga tests/in/tri.wgsl - --config-json '{"output_kind": "spvasm", "spv_out": {"capabilities": ["Shader"]}}'
; SPIR-V
; Version: 1.0
; Generator: rspirv
; Bound: 35
OpCapability Shader
%1 = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %15 "vs_main" %10 %13
OpEntryPoint Fragment %29 "fs_main" %28
OpExecutionMode %29 OriginUpperLeft
OpName %6 "tint"
OpName %10 "i"
OpName %15 "vs_main"
OpName %29 "fs_main"
OpDecorate %6 DescriptorSet 0
OpDecorate %6 Binding 0
OpDecorate %7 Block
OpMemberDecorate %7 0 Offset 0
OpDecorate %10 BuiltIn VertexIndex
OpDecorate %13 BuiltIn Position
OpDecorate %28 Location 0
%2 = OpTypeVoid
%4 = OpTypeFloat 32
%3 = OpTypeVector %4 4
%5 = OpTypeInt 32 0
%7 = OpTypeStruct %3
%8 = OpTypePointer Uniform %7
%6 = OpVariable  %8  Uniform
%11 = OpTypePointer Input %5
%10 = OpVariable  %11  Input
%14 = OpTypePointer Output %3
%13 = OpVariable  %14  Output
%16 = OpTypeFunction %2
%17 = OpConstant  %4  0
%18 = OpConstant  %4  1
%22 = OpTypePointer Output %4
%23 = OpConstant  %5  1
%28 = OpVariable  %14  Output
%30 = OpTypePointer Uniform %3
%31 = OpConstant  %5  0
%15 = OpFunction  %2  None %16
%9 = OpLabel
%12 = OpLoad  %5  %10
OpBranch %19
%19 = OpLabel
%20 = OpConvertUToF  %4  %12
%21 = OpCompositeConstruct  %3  %20 %17 %17 %18
OpStore %13 %21
%24 = OpAccessChain  %22  %13 %23
%25 = OpLoad  %4  %24
%26 = OpFNegate  %4  %25
OpStore %24 %26
OpReturn
OpFunctionEnd
%29 = OpFunction  %2  None %16
%27 = OpLabel
%32 = OpAccessChain  %30  %6 %31
OpBranch %33
%33 = OpLabel
%34 = OpLoad  %3  %32
OpStore %28 %34
OpReturn
OpFunctionEnd
$ naga tests/in/compute.wgsl --config-json '{"format": "json"}'
{
  "version": 1,
  "success": true,
  "diagnostics": [],
  "reflection": {
    "types": [],
    "resources": [],
    "overrides": [],
    "entryPoints": [
      {
        "name": "main",
        "stage": "Compute",
        "inputs": [],
        "outputs": [],
        "resources": [],
        "samplingPairs": [],
        "workgroupSize": [
          1,
          1,
          1
        ],
        "workgroupSizeFromOverrides": [
          false,
          false,
          false
        ],
        "workgroupStorageSize": 0,
        "dualSourceBlending": false,
        "taskPayloadSize": null,
        "meshInfo": null,
        "immediateUsage": {
          "Valid": {
            "slots": 0,
            "size": 0
          }
        },
        "rayTracingPayload": null
      }
    ]
  }
}

$ naga --color never --config-json '{}' tests/in/tri.wgsl
Validation successful

```

## Flags conflict with a config

```console
$ naga tests/in/tri.wgsl --config-json '{}' --force-loop-bounding false
? 2
error: the argument '--force-loop-bounding <FORCE_LOOP_BOUNDING>' cannot be used with:
  --config <CONFIG>
  --config-json <CONFIG_JSON>

Usage: naga[EXE] --force-loop-bounding <FORCE_LOOP_BOUNDING> <FILES>...

For more information, try '--help'.

$ naga tests/in/tri.wgsl --config-json '{}' --spirv-version 1.5
? 2
error: the argument '--spirv-version <SPIRV_VERSION>' cannot be used with:
  --config <CONFIG>
  --config-json <CONFIG_JSON>

Usage: naga[EXE] --spirv-version <SPIRV_VERSION> <FILES>...

For more information, try '--help'.

$ naga tests/in/tri.wgsl --config x.json --config-json '{}'
? 2
error: the argument '--config <CONFIG>' cannot be used with '--config-json <CONFIG_JSON>'

Usage: naga[EXE] --config <CONFIG> <FILES>...

For more information, try '--help'.

$ naga tests/in/tri.wgsl - --config-json '{}' --compact
? 2
error: the argument '--compact' cannot be used with:
  --config <CONFIG>
  --config-json <CONFIG_JSON>

Usage: naga[EXE] --compact <FILES>...

For more information, try '--help'.

$ naga tests/in/tri.wgsl - --config-json '{}' --dxc
? 2
error: the argument '--dxc' cannot be used with:
  --config <CONFIG>
  --config-json <CONFIG_JSON>

Usage: naga[EXE] --dxc <FILES>...

For more information, try '--help'.

$ naga tests/in/tri.wgsl - --config-json '{}' --before-compaction pre.txt
? 2
error: the argument '--before-compaction <BEFORE_COMPACTION>' cannot be used with:
  --config <CONFIG>
  --config-json <CONFIG_JSON>

Usage: naga[EXE] --before-compaction <BEFORE_COMPACTION> <FILES>...

For more information, try '--help'.

$ naga - --input-kind wgsl --config-json '{}'
? 2
error: the argument '--input-kind <INPUT_KIND>' cannot be used with:
  --config <CONFIG>
  --config-json <CONFIG_JSON>

Usage: naga[EXE] --input-kind <INPUT_KIND> <FILES>...

For more information, try '--help'.

```
