+++
category = "bug-fixes"
area = "naga"
+++

The exponent returned by `frexp` for `f16` and `f64` inputs now has type `i32`, as required by WGSL and SPIR-V.
