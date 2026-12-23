+++
category = "changes"
area = "vulkan"
+++

Custom `pNext` chains for Vulkan swapchains are now configured with the `swapchain_create_chain` field of `struct VulkanSurfaceConfiguration` passed to `Surface::configure` rather than by calling the `set_next_swapchain_create_chain` method on the surface.
