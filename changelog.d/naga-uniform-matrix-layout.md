+++
category = "bug-fixes"
area = "naga"
+++

Fix the layout of `matCx2<f32>` in GLSL uniform buffers ([#4371](https://github.com/gfx-rs/wgpu/issues/4371)) and of `matCx3<f16>` and `matCx4<f16>` in SPIR-V and HLSL uniform buffers (the uniform half of [#10083](https://github.com/gfx-rs/wgpu/issues/10083)). The HLSL backend also now pads `f16` and `i16` scalars and vectors in uniform buffers to their correct offsets.
