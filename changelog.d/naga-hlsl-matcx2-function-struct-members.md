+++
category = "bug-fixes"
area = "naga"
+++

Fix the HLSL backend losing whole-matrix stores to `matCx2` members of function-space structs ([#10658](https://github.com/gfx-rs/wgpu/issues/10658)), and generating invalid HLSL when a pointer to such a member is passed to a function ([#7415](https://github.com/gfx-rs/wgpu/issues/7415)).
