+++
category = "bug-fixes"
area = "naga"
+++

Fixed invalid SPIR-V debug instruction ordering for ray-tracing shaders that use invocation reordering, which could cause Vulkan validation to reject the shader module.
