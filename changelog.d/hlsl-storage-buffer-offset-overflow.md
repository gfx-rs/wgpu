+++
category = "bug-fixes"
area = "naga"
+++

Fix the HLSL backend panicking or wrapping to an in-bounds address when a constant index into a runtime-sized storage buffer overflows the 32-bit byte offset.
