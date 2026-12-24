+++
category = "bug-fixes"
area = "naga"
+++

The HLSL backend now writes `f16` as `float16_t` rather than `half`, so compiling without `-enable-16bit-types` fails instead of silently treating `f16` values as 32-bit floats.
