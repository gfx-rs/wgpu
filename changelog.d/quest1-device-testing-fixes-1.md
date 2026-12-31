+++
category = "bug-fixes"
area = "vulkan"
+++

If the Vulkan loader lists `VK_EXT_debug_utils` but instance creation rejects it, retry without it. Previously `InstanceFlags::DEBUG`, which debug builds enable by default, made the Vulkan backend unavailable on devices such as the Oculus Quest 1.
