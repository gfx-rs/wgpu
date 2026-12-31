+++
category = "performance"
area = "vulkan"
+++

Allocate Vulkan `MAP_WRITE` staging buffers in non-device-local host memory when available instead of BAR/ReBAR VRAM, and allocate `MAP_READ | MAP_WRITE` buffers in `GpuToCpu` cached host memory.
