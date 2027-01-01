+++
category = "bug-fixes"
area = "vulkan"
+++

Qualcomm's Vulkan driver on Windows ignores the timeout of `vkWaitSemaphores`, so `Device::poll` with a timeout never timed out there. wgpu now polls the semaphore on that driver instead.
