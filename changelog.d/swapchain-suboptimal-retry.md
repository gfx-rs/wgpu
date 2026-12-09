+++
category = "bug-fixes"
area = "vulkan"
+++

Create the swapchain again when NVIDIA on Wayland returns `VK_SUBOPTIMAL_KHR` without one from `vkCreateSwapchainKHR`.
