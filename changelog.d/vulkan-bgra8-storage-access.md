+++
category = "bug-fixes"
area = "vulkan"
+++

Stop reporting read-only and read-write storage access for `Bgra8Unorm`, which would need `shaderStorageImageReadWithoutFormat`.
