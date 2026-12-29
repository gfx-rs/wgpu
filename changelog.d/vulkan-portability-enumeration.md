+++
category = "changes"
area = "vulkan"
+++

`wgpu` now enables `VK_KHR_portability_enumeration`, if available, on non-Apple platforms, so `InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER` can expose portability drivers. Without the instance flag, available adapters are generally unchanged.
