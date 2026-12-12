+++
category = "bug-fixes"
area = "naga"
+++

Fix a panic in the MSL and HLSL backends when a runtime float is converted to `i16` or `u16`. HLSL now clamps these conversions like the 32-bit and 64-bit ones. Converting a large `f16` to `i16` now gives 32752, the largest `f16` value that fits, in all backends and in constant expressions.
