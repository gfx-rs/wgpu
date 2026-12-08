+++
category = "changes"
area = "naga"
+++

The SPIR-V, HLSL, GLSL and MSL backends inline the calls they cannot express themselves, and return a new `NeedsInline` error if a call is left that they cannot write. The SPIR-V writer previously emitted invalid SPIR-V for pointer arguments to part of a variable. `FunctionError::InvalidArgumentPointerSpace` was removed.
