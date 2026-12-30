+++
category = "bug-fixes"
area = "naga"
+++

GLSL input now accepts matrices with two rows, such as `mat2`, in `layout(push_constant)` blocks, except in nested structs. The default layout of these blocks is now std430, as `GL_KHR_vulkan_glsl` requires.
