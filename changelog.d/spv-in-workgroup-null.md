+++
category = "bug-fixes"
area = "naga"
+++

Fixed `spv-in` to accept `OpConstantNull` initializers on `Workgroup` variables (permitted by `VUID-StandaloneSpirv-OpVariable-04734` and emitted for `VK_KHR_zero_initialize_workgroup_memory`).
