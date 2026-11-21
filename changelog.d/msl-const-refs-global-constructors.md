+++
category = "bug-fixes"
area = "naga"
+++

Fix `cannot have global constructors` errors on Metal for constants that refer to other named constants of matrix, struct, or array type, which the SPIR-V frontend can produce.
