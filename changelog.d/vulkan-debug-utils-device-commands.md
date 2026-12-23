+++
category = "bug-fixes"
area = "vulkan"
+++

Leave debug labels and object names off, instead of aborting, on a driver that lists `VK_EXT_debug_utils` but returns null from `vkGetDeviceProcAddr` for its device commands, as an Adreno 730 driver on Android 13 does.
