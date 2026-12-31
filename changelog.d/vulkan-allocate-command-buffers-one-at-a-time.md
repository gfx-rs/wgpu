+++
category = "bug-fixes"
area = "vulkan"
+++

On Adreno 5xx GPUs, holding thousands of finished but unsubmitted command buffers no longer exhausts the process's memory mappings. wgpu now allocates Vulkan command buffers one at a time instead of 16 at once.
