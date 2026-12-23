+++
category = "bug-fixes"
area = "vulkan"
+++

Detect and use promoted Vulkan 1.1–1.3 core features (`VK_KHR_get_physical_device_properties2`, `VK_KHR_16bit_storage`, `VK_KHR_timeline_semaphore`, `VK_KHR_buffer_device_address`, `VK_KHR_shader_atomic_int64`, `VK_EXT_image_robustness`, and `VK_EXT_texture_compression_astc_hdr`) when drivers omit their legacy extension names.
