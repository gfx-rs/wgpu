+++
category = "performance"
area = "vulkan"
+++

Allocated Vulkan staging buffers (`MAP_WRITE` with no GPU usages other than `COPY_SRC`) in non-device-local host memory when available rather than BAR/ReBAR VRAM, and allocated `MAP_READ | MAP_WRITE` buffers with `GpuToCpu` (cached host memory).
