+++
category = "bug-fixes"
area = "naga"
+++

The `exp` member of the result of `frexp` is now an `i32` for `f16` arguments, as WGSL requires, instead of an `i16`. This made the SPIR-V output invalid. The Metal and HLSL helpers for `frexp` and `modf` now also take `half` arguments for `f16` instead of `float`.
