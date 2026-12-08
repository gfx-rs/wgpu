+++
category = "bug-fixes"
area = "vulkan"
+++

On Qualcomm's proprietary driver, bounds-check storage and uniform buffer accesses in shaders even when `robustBufferAccess2` is enabled. The driver dropped stores and read zero when an index was a masked value whose unmasked bits were out of range, which made every indirect draw validated by wgpu draw nothing on an Adreno 740.
