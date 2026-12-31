+++
category = "bug-fixes"
area = "vulkan"
+++

A command encoder now frees the command buffers its last recording did not use when it is reset, keeping at most that many rounded up to a multiple of 4, and allocates them 4 at a time instead of 16. Previously each pooled encoder kept every command buffer it had ever allocated, which on drivers that hold a large host allocation per command buffer grew native memory by hundreds of MiB.
