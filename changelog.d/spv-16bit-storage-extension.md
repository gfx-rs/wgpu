+++
category = "bug-fixes"
area = "naga"
+++

Fix invalid SPIR-V below version 1.3 for shaders that use 16-bit types only in casts. The `SPV_KHR_16bit_storage` extension was missing.
