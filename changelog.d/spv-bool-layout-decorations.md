+++
category = "bug-fixes"
area = "naga"
+++

Stop emitting `ArrayStride`, `Offset` and `MatrixStride` decorations in SPIR-V for arrays and structs that contain a `bool`. Such types are never host-shareable, and the decorations described a one-byte `bool`. Arm's proprietary Mali driver (seen with `r20p0` on a Mali-G52) honored them, so an `array<bool, N>` element read as `a[i] || a[i + 1]`.
