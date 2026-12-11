+++
category = "bug-fixes"
area = "vulkan"
+++

On Qualcomm Adreno 5xx GPUs, shaders that read the stencil aspect of a `Stencil8` or `Depth24PlusStencil8` texture now get the stored values. The driver returned wrong values unless the texture could also be copied from.
