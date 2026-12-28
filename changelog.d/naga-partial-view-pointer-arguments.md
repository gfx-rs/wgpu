+++
category = "changes"
area = "naga"
+++

Implement a subset of the `unrestricted_pointer_parameters` language extension on select backends.

- MSL, HLSL, and GLSL support pointers to struct members or array elements as function arguments.
- The SPIR-V backend now rejects such pointers with an error, rather than panicking.
- Pointers to the storage, uniform, or workgroup address spaces are still not supported on any backend.
