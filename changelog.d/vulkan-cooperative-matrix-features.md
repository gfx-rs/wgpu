+++
category = "bug-fixes"
area = "vulkan"
+++

Fixed Vulkan `EXPERIMENTAL_COOPERATIVE_MATRIX` detection to require Vulkan 1.3+, the `cooperativeMatrix` feature, compute stage support, and a usable non-saturating float configuration. `Adapter::cooperative_matrix_properties` now returns an empty list when the feature is unsupported and omits `f16` entries when `SHADER_F16` is unavailable. Vulkan devices now enable `cooperativeMatrixRobustBufferAccess` when supported alongside `robustBufferAccess`.
