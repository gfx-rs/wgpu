+++
category = "bug-fixes"
area = "naga"
+++

Fix SPIR-V for cooperative matrices that only appear as expression results, such as `let m = coopLoad<...>(...)`. The module declared `CooperativeMatrixKHR` without the `SPV_KHR_cooperative_matrix` extension or the Vulkan memory model, so Vulkan rejected it.
