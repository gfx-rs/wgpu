+++
category = "bug-fixes"
area = "naga"
+++

Hexadecimal `f16` literals, such as `0x1p-4h`, are now accepted when the value can be represented exactly as an `f16`, instead of always being rejected as not representable.
