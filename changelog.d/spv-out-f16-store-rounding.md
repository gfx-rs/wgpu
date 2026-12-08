+++
category = "changes"
area = "naga"
+++

Naga's SPIR-V backend now applies `FPRoundingMode RTE` to single-use `f32`/`f64`-to-`f16` scalar and vector conversions stored directly to a storage buffer, selecting round-to-nearest-even instead of an implementation-defined rounding mode.
