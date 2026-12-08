+++
category = "bug-fixes"
area = "vulkan"
+++

On Qualcomm Adreno GPUs, `Rg8Unorm` textures get their own memory allocation, because the driver sometimes sampled wrong values from ones that shared memory with resources freed earlier.
