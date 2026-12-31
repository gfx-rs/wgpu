+++
category = "bug-fixes"
area = "vulkan"
+++

On Qualcomm Adreno GPUs, `pack4xU8`, `pack4xI8`, `unpack4xU8` and `unpack4xI8` (and their `Clamp` variants) now return correct results. The driver miscompiled the 8-bit integer vector code that naga emits when `shaderInt8` is available.
