+++
category = "bug-fixes"
area = "naga"
+++

Polyfill `i16` and `u16` shader inputs and outputs in the SPIR-V backend with `i32` and `u32` when `StorageInputOutput16` is not used, as was already done for `f16`. Previously these shaders were invalid SPIR-V.
