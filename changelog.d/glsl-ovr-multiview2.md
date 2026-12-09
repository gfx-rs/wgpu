+++
category = "changes"
area = "naga"
+++

The GLSL backend now uses `GL_OVR_multiview2` for `@builtin(view_index)` on all targets. Previously, non-WebGL targets used `GL_EXT_multiview`, which is a Vulkan GLSL extension.
