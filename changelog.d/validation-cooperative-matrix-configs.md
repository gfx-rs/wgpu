+++
category = "bug-fixes"
area = "validation"
+++

Shader validation now rejects cooperative matrix types and operations when `EXPERIMENTAL_COOPERATIVE_MATRIX` is not enabled on the device, for saturating-accumulation configurations, and for `f16` without `SHADER_F16`.
