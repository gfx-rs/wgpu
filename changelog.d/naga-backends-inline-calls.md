+++
category = "changes"
area = "naga"
+++

The SPIR-V, HLSL, GLSL and MSL backends inline the calls they cannot express themselves, and return a new `NeedsInline` error if a call is left that they cannot write. The SPIR-V writer previously emitted invalid SPIR-V for pointer arguments to part of a variable. The HLSL backend now inlines such calls too, since HLSL `inout` parameters copy the value in and out. `FunctionError::InvalidArgumentPointerSpace` was removed.
