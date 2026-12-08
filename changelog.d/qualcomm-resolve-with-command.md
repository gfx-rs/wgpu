+++
category = "bug-fixes"
area = "vulkan"
+++

On Qualcomm Adreno GPUs, multisampled sRGB attachments now resolve in linear space, and a render pass that loads a multisampled attachment and resolves it without drawing now resolves. wgpu resolves these cases with `vkCmdResolveImage` after the pass when it created both textures; surface textures keep the driver's resolve.
