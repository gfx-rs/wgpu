+++
category = "bug-fixes"
area = "vulkan"
+++

Allow host-writable (`MAP_WRITE`) buffers to fall back to host memory when a BAR heap exceeds `MemoryBudgetThresholds`, avoid false device loss on full BAR or `LAZILY_ALLOCATED` heaps and false OOM on zero `heapBudget`, and skip memory-budget checks instead of panicking when `VK_KHR_get_physical_device_properties2` is unavailable.
