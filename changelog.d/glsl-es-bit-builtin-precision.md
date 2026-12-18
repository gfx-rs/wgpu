+++
category = "bug-fixes"
area = "naga"
+++

In GLSL ES output, keep the results of `countOneBits`, `countLeadingZeros`, `countTrailingZeros`, `firstLeadingBit` and `firstTrailingBit` at 32 bits. The GLSL built-ins return `lowp int`, which some drivers evaluate with 16-bit integers.
