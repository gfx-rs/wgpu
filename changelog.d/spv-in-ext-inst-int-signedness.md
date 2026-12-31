+++
category = "bug-fixes"
area = "naga"
+++

The SPIR-V front end now reads GLSL.std.450 `UMin`, `UMax`, `UClamp`, `SMin`, `SMax`, `SClamp`, `SAbs`, `SSign`, `FindUMsb` and `FindSMsb` with the opcode's signedness, casting operands and the result as needed. Previously, mixed signed and unsigned operands failed validation and `UMin` on signed operands lost its unsigned semantics. Naga's own SPIR-V writer emits such instructions for `BoundsCheckPolicy::Restrict`.
