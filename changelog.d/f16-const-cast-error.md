+++
category = "bug-fixes"
area = "naga"
+++

Report a shader-creation error instead of panicking when a const-expression converts a value outside the finite range of `f16` to `f16`, such as `f16(65520i)`. Converting an `f16` constant to an integer no longer panics either.
