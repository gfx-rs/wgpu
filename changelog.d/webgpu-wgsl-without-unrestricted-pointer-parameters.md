+++
category = "added"
area = "webgpu"
+++

Shaders given as Naga IR, SPIR-V or GLSL are translated to WGSL that doesn't need the `unrestricted_pointer_parameters` language extension if the browser doesn't support it.
