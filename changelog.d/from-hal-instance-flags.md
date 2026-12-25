+++
category = "bug-fixes"
area = "general"
+++

`Instance::from_hal` keeps the flags the HAL instance was created with, such as `InstanceFlags::STRICT_WEBGPU_COMPLIANCE` and `VALIDATION_INDIRECT_CALL`, on Vulkan, Metal, DX12 and EGL. Previously the instance used `InstanceFlags::default()`.
