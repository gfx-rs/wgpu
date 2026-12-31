+++
category = "bug-fixes"
area = "naga"
+++

WGSL output now keeps the padding from `@size`, `@align` and SPIR-V offsets, so the members after it have the correct offsets. This includes padding before the first member.
