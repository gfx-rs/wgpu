+++
category = "bug-fixes"
area = "naga"
+++

Fix invalid SPIR-V for `textureLoad` with unsigned coordinates under the `Restrict` image bounds check policy, which wgpu's Vulkan backend uses on devices without robust image access.
