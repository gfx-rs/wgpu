+++
category = "bug-fixes"
area = "naga"
+++

The SPIR-V backend now stores immediates that contain `f16` values as 32-bit words, so they work on Vulkan devices without `storagePushConstant16` ([#10083](https://github.com/gfx-rs/wgpu/issues/10083)).
