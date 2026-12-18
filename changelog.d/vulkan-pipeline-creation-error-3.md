+++
category = "bug-fixes"
area = "vulkan"
+++

Report `VK_ERROR_DEVICE_LOST` from any Vulkan command as a lost device. Some commands reported it as an unexpected error, so the device-lost callback said "Unexpected error variant (driver implementation is at fault)" for a GPU fault.
