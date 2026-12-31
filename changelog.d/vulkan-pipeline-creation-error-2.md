+++
category = "bug-fixes"
area = "vulkan"
+++

A `vkCreateGraphicsPipelines`, `vkCreateComputePipelines` or `vkCreateRayTracingPipelinesKHR` call that fails with a result other than out-of-memory or device-lost (drivers return `VK_ERROR_INITIALIZATION_FAILED` or `VK_ERROR_UNKNOWN` for shaders they cannot compile) now fails that pipeline with an internal error naming the command and the result. It used to lose the device.
