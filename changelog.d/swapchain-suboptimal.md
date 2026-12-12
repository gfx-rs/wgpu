+++
category = "bug-fixes"
area = "vulkan"
+++

Don't lose the device when `vkCreateSwapchainKHR` returns `VK_SUBOPTIMAL_KHR`. It is now reported as an outdated surface.
