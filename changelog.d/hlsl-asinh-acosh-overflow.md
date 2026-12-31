+++
category = "bug-fixes"
area = "naga"
+++

Fix HLSL `asinh` and `acosh` lowering to emit overflow-safe helper functions (`naga_asinh` and `naga_acosh`), avoiding catastrophic cancellation on negative `asinh`, wrong-sign `+inf` on large negative `asinh`, and premature `+inf` on large `asinh`/`acosh` inputs for both `f32` and `f16`.
