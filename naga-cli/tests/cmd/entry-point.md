## --entry-point

```console
$ naga --entry-point fs_main tests/in/tri.wgsl - --output-kind spvasm
; SPIR-V
; Version: 1.0
; Generator: rspirv
; Bound: 19
OpCapability Shader
%1 = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %12 "fs_main" %10
OpExecutionMode %12 OriginUpperLeft
OpName %6 "tint"
OpName %12 "fs_main"
OpDecorate %6 DescriptorSet 0
OpDecorate %6 Binding 0
OpDecorate %7 Block
OpMemberDecorate %7 0 Offset 0
OpDecorate %10 Location 0
%2 = OpTypeVoid
%4 = OpTypeFloat 32
%3 = OpTypeVector %4 4
%5 = OpTypeInt 32 0
%7 = OpTypeStruct %3
%8 = OpTypePointer Uniform %7
%6 = OpVariable  %8  Uniform
%11 = OpTypePointer Output %3
%10 = OpVariable  %11  Output
%13 = OpTypeFunction %2
%14 = OpTypePointer Uniform %3
%15 = OpConstant  %5  0
%12 = OpFunction  %2  None %13
%9 = OpLabel
%16 = OpAccessChain  %14  %6 %15
OpBranch %17
%17 = OpLabel
%18 = OpLoad  %3  %16
OpStore %10 %18
OpReturn
OpFunctionEnd
$ naga --entry-point bogus tests/in/tri.wgsl - --output-kind spvasm
? 1
error: Unable to find the entry point: bogus

```

## --entry-point filters HLSL and MSL output

```console
$ naga tests/in/tri.wgsl - --output-kind hlsl
cbuffer tint : register(b0) { float4 tint; }

float4 vs_main(uint i : SV_VertexID) : SV_Position
{
    return float4(float(i), 0.0, 0.0, 1.0);
}

float4 fs_main() : SV_Target0
{
    float4 _e1 = tint;
    return _e1;
}

$ naga --entry-point fs_main tests/in/tri.wgsl - --output-kind hlsl
cbuffer tint : register(b0) { float4 tint; }

float4 fs_main() : SV_Target0
{
    float4 _e1 = tint;
    return _e1;
}

$ naga --entry-point fs_main tests/in/tri.wgsl - --output-kind metal
// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


struct fs_mainOutput {
    metal::float4 member [[color(0)]];
};
fragment fs_mainOutput fs_main(
  constant metal::float4& tint [[user(fake0)]]
) {
    metal::float4 _e1 = tint;
    return fs_mainOutput { _e1 };
}

```
