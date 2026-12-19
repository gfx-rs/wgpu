+++
category = "bug-fixes"
area = "naga"
+++

Rename struct members that would shadow a type name, so generated HLSL and MSL for such structs compiles. DXC rejected the previous output with `must use 'struct' tag to refer to type ...`.
