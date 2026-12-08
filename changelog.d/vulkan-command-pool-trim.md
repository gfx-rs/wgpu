+++
category = "bug-fixes"
area = "vulkan"
+++

Command encoders no longer hold on to every command buffer they ever used; buffers that went unused at every reset over the last 64 resets are freed and the pool trimmed. The window is set by the new `VulkanBackendOptions::command_pool_trim_window` (`BackendOptions::vulkan`, or the `WGPU_VULKAN_COMMAND_POOL_TRIM_WINDOW` environment variable) and is worth tuning to the application's submission pattern; `1` trims to what the last submission used. `wgpu_hal::vulkan::Instance::from_raw` has a new `command_pool_trim_window` argument; pass `VulkanBackendOptions::DEFAULT_COMMAND_POOL_TRIM_WINDOW` for the default.
