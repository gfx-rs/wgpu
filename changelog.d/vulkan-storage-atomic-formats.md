+++
category = "bug-fixes"
area = "vulkan"
+++

Only report `STORAGE_ATOMIC` for `R32Uint`, `R32Sint` and `R64Uint` storage images, the formats shaders can use atomically.
