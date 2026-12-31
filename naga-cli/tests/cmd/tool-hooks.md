## Hooks need a matching output

```console
$ naga tests/in/compute.wgsl --spirv-val
? 1
error: --spirv-val requires a SPIR-V (.spv or .spvasm) output

$ naga tests/in/compute.wgsl --spirv-opt
? 1
error: --spirv-opt requires a SPIR-V (.spv or .spvasm) output

$ naga tests/in/compute.wgsl --dxc
? 1
error: --dxc requires an HLSL (.hlsl) output

$ naga tests/in/compute.wgsl - --output-kind spv --metallib
? 1
error: --metallib requires an MSL (.metal) output

```

## Tool paths

```console
$ naga --dxc-path /usr/bin/dxc tests/in/tri.wgsl
? 2
error: the following required arguments were not provided:
  --dxc

Usage: naga[EXE] --dxc --dxc-path <DXC_PATH> <FILES>...

For more information, try '--help'.

$ naga --xcrun-path /nonexistent/xcrun tests/in/tri.wgsl - --output-kind metal
? 2
error: the following required arguments were not provided:
  --metallib

Usage: naga[EXE] --metallib --xcrun-path <XCRUN_PATH> --output-kind <OUTPUT_KIND> <FILES>...

For more information, try '--help'.

$ naga --spirv-val --spirv-val-path /nonexistent/spirv-val tests/in/tri.wgsl - --output-kind spv
? 1
error: failed to run spirv-val (/nonexistent/spirv-val): 
	[..]

$ naga tests/in/compute.spvasm --spirv-as-path /nonexistent/spirv-as
? 1
error: failed to run spirv-as (/nonexistent/spirv-as): 
	[..]

```
