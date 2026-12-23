+++
category = "bug-fixes"
area = "vulkan"
+++

On Qualcomm Adreno 5xx GPUs, a render pass that clears depth but loads stencil (or the reverse) on a multisampled `Depth24PlusStencil8` attachment no longer leaves the first pixel's stencil samples bleeding into each other in later passes.
