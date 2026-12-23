+++
category = "bug-fixes"
area = "naga"
+++

Prevent invalid bit shifts in GLSL/SPIR-V by wrapping the right operand, as required by the WGSL spec.
