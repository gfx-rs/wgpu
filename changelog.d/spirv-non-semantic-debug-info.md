+++
category = "added"
area = "naga"
+++

Added the `DEBUG_INFO_NON_SEMANTIC` SPIR-V writer flag, which emits `NonSemantic.Shader.DebugInfo.100` instructions for shader-to-source correlation instead of `OpLine`/`OpSource`. This requires `VK_KHR_shader_non_semantic_info` (core in Vulkan 1.3 / SPIR-V 1.6).
