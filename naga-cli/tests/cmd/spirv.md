## Loop bounding

```console
$ naga tests/in/loop.wgsl - --output-kind spvasm
; SPIR-V
; Version: 1.0
; Generator: rspirv
; Bound: 44
OpCapability Shader
%1 = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %5 "main"
OpExecutionMode %5 LocalSize 1 1 1
OpName %5 "main"
OpName %10 "i"
OpName %27 "loop_bound"
%2 = OpTypeVoid
%3 = OpTypeInt 32 1
%6 = OpTypeFunction %2
%7 = OpConstant  %3  0
%8 = OpConstant  %3  4
%9 = OpConstant  %3  1
%11 = OpTypePointer Function %3
%17 = OpTypeInt 32 0
%18 = OpTypeVector %17 2
%19 = OpTypePointer Function %18
%20 = OpTypeBool
%21 = OpTypeVector %20 2
%22 = OpConstant  %17  0
%23 = OpConstantComposite  %18  %22 %22
%24 = OpConstant  %17  1
%25 = OpConstant  %17  4294967295
%26 = OpConstantComposite  %18  %25 %25
%5 = OpFunction  %2  None %6
%4 = OpLabel
%10 = OpVariable  %11  Function %7
%27 = OpVariable  %19  Function %26
OpBranch %12
%12 = OpLabel
OpBranch %13
%13 = OpLabel
OpLoopMerge %14 %16 None
OpBranch %28
%28 = OpLabel
%29 = OpLoad  %18  %27
%30 = OpIEqual  %21  %23 %29
%31 = OpAll  %20  %30
OpSelectionMerge %32 None
OpBranchConditional %31 %14 %32
%32 = OpLabel
%33 = OpCompositeExtract  %17  %29 1
%34 = OpIEqual  %20  %33 %22
%35 = OpSelect  %17  %34 %24 %22
%36 = OpCompositeConstruct  %18  %35 %24
%37 = OpISub  %18  %29 %36
OpStore %27 %37
OpBranch %15
%15 = OpLabel
%38 = OpLoad  %3  %10
%39 = OpIEqual  %20  %38 %8
OpSelectionMerge %40 None
OpBranchConditional %39 %41 %40
%41 = OpLabel
OpBranch %14
%40 = OpLabel
%42 = OpLoad  %3  %10
%43 = OpIAdd  %3  %42 %9
OpStore %10 %43
OpBranch %16
%16 = OpLabel
OpBranch %13
%14 = OpLabel
OpReturn
OpFunctionEnd
$ naga tests/in/loop.wgsl - --output-kind spvasm --force-loop-bounding false
; SPIR-V
; Version: 1.0
; Generator: rspirv
; Bound: 24
OpCapability Shader
%1 = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %5 "main"
OpExecutionMode %5 LocalSize 1 1 1
OpName %5 "main"
OpName %10 "i"
%2 = OpTypeVoid
%3 = OpTypeInt 32 1
%6 = OpTypeFunction %2
%7 = OpConstant  %3  0
%8 = OpConstant  %3  4
%9 = OpConstant  %3  1
%11 = OpTypePointer Function %3
%18 = OpTypeBool
%5 = OpFunction  %2  None %6
%4 = OpLabel
%10 = OpVariable  %11  Function %7
OpBranch %12
%12 = OpLabel
OpBranch %13
%13 = OpLabel
OpLoopMerge %14 %16 None
OpBranch %15
%15 = OpLabel
%17 = OpLoad  %3  %10
%19 = OpIEqual  %18  %17 %8
OpSelectionMerge %20 None
OpBranchConditional %19 %21 %20
%21 = OpLabel
OpBranch %14
%20 = OpLabel
%22 = OpLoad  %3  %10
%23 = OpIAdd  %3  %22 %9
OpStore %10 %23
OpBranch %16
%16 = OpLabel
OpBranch %13
%14 = OpLabel
OpReturn
OpFunctionEnd
```

## Backend option flags

```console
$ naga --task-limits 8,8 tests/in/compute.wgsl - --output-kind spvasm
; SPIR-V
; Version: 1.0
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
$ naga --fake-missing-bindings false tests/in/compute.wgsl - --output-kind spvasm
; SPIR-V
; Version: 1.0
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
$ naga --ray-query-initialization-tracking false tests/in/compute.wgsl - --output-kind spvasm
; SPIR-V
; Version: 1.0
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
$ naga --index-bounds-check-policy restrict --buffer-bounds-check-policy read-zero-skip-write --image-load-bounds-check-policy unchecked tests/in/bounds.wgsl - --output-kind spvasm
; SPIR-V
; Version: 1.0
; Generator: rspirv
; Bound: 39
OpCapability Shader
OpExtension "SPV_KHR_storage_buffer_storage_class"
%1 = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %15 "main" %10 %13
OpExecutionMode %15 OriginUpperLeft
OpName %6 "arr"
OpName %10 "pos"
OpName %15 "main"
OpDecorate %4 ArrayStride 4
OpDecorate %6 NonWritable
OpDecorate %6 DescriptorSet 0
OpDecorate %6 Binding 0
OpDecorate %7 Block
OpMemberDecorate %7 0 Offset 0
OpDecorate %10 BuiltIn FragCoord
OpDecorate %13 Location 0
%2 = OpTypeVoid
%3 = OpTypeFloat 32
%4 = OpTypeRuntimeArray %3
%5 = OpTypeVector %3 4
%7 = OpTypeStruct %4
%8 = OpTypePointer StorageBuffer %7
%6 = OpVariable  %8  StorageBuffer
%11 = OpTypePointer Input %5
%10 = OpVariable  %11  Input
%14 = OpTypePointer Output %5
%13 = OpVariable  %14  Output
%16 = OpTypeFunction %2
%17 = OpTypePointer StorageBuffer %4
%19 = OpTypeInt 32 0
%18 = OpConstant  %19  0
%21 = OpConstant  %3  0
%22 = OpConstant  %3  1
%25 = OpConstant  %3  4294967000
%28 = OpTypePointer StorageBuffer %3
%31 = OpTypeBool
%33 = OpConstantNull  %3
%15 = OpFunction  %2  None %16
%9 = OpLabel
%12 = OpLoad  %5  %10
%20 = OpAccessChain  %17  %6 %18
OpBranch %23
%23 = OpLabel
%24 = OpCompositeExtract  %3  %12 0
%26 = OpExtInst  %3  %1 FClamp %24 %21 %25
%27 = OpConvertFToU  %19  %26
%29 = OpArrayLength  %19  %6 0
%30 = OpULessThan  %31  %27 %29
OpSelectionMerge %34 None
OpBranchConditional %30 %35 %34
%35 = OpLabel
%32 = OpAccessChain  %28  %20 %27
%36 = OpLoad  %3  %32
OpBranch %34
%34 = OpLabel
%37 = OpPhi  %3  %33 %23 %36 %35
%38 = OpCompositeConstruct  %5  %37 %21 %21 %22
OpStore %13 %38
OpReturn
OpFunctionEnd
```

## --keep-coordinate-space

```console
$ naga --entry-point vs_main tests/in/tri.wgsl - --output-kind spvasm
; SPIR-V
; Version: 1.0
; Generator: rspirv
; Bound: 24
OpCapability Shader
%1 = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %12 "vs_main" %7 %10
OpName %7 "i"
OpName %12 "vs_main"
OpDecorate %7 BuiltIn VertexIndex
OpDecorate %10 BuiltIn Position
%2 = OpTypeVoid
%4 = OpTypeFloat 32
%3 = OpTypeVector %4 4
%5 = OpTypeInt 32 0
%8 = OpTypePointer Input %5
%7 = OpVariable  %8  Input
%11 = OpTypePointer Output %3
%10 = OpVariable  %11  Output
%13 = OpTypeFunction %2
%14 = OpConstant  %4  0
%15 = OpConstant  %4  1
%19 = OpTypePointer Output %4
%20 = OpConstant  %5  1
%12 = OpFunction  %2  None %13
%6 = OpLabel
%9 = OpLoad  %5  %7
OpBranch %16
%16 = OpLabel
%17 = OpConvertUToF  %4  %9
%18 = OpCompositeConstruct  %3  %17 %14 %14 %15
OpStore %10 %18
%21 = OpAccessChain  %19  %10 %20
%22 = OpLoad  %4  %21
%23 = OpFNegate  %4  %22
OpStore %21 %23
OpReturn
OpFunctionEnd
$ naga --entry-point vs_main --keep-coordinate-space tests/in/tri.wgsl - --output-kind spvasm
; SPIR-V
; Version: 1.0
; Generator: rspirv
; Bound: 19
OpCapability Shader
%1 = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %12 "vs_main" %7 %10
OpName %7 "i"
OpName %12 "vs_main"
OpDecorate %7 BuiltIn VertexIndex
OpDecorate %10 BuiltIn Position
%2 = OpTypeVoid
%4 = OpTypeFloat 32
%3 = OpTypeVector %4 4
%5 = OpTypeInt 32 0
%8 = OpTypePointer Input %5
%7 = OpVariable  %8  Input
%11 = OpTypePointer Output %3
%10 = OpVariable  %11  Output
%13 = OpTypeFunction %2
%14 = OpConstant  %4  0
%15 = OpConstant  %4  1
%12 = OpFunction  %2  None %13
%6 = OpLabel
%9 = OpLoad  %5  %7
OpBranch %16
%16 = OpLabel
%17 = OpConvertUToF  %4  %9
%18 = OpCompositeConstruct  %3  %17 %14 %14 %15
OpStore %10 %18
OpReturn
OpFunctionEnd
```

## SPIR-V version

```console
$ naga tests/in/tri.wgsl - --output-kind spvasm --spirv-version 1.3
; SPIR-V
; Version: 1.3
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
$ naga tests/in/tri.wgsl - --output-kind spv --spirv-version 2.0
? 2
error: invalid value '2.0' for '--spirv-version <SPIRV_VERSION>'
  [possible values: 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]

  tip: a similar value exists: '1.0'

For more information, try '--help'.

```
