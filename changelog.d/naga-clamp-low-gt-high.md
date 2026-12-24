+++
category = "bug-fixes"
area = "naga"
+++

In the HLSL, MSL and GLSL backends, write `clamp(e, low, high)` as `min(max(e, low), high)`. When `low` was greater than `high` and the values were known to the downstream compiler (for example, passed through a `let`), DXC, FXC and some GL drivers could fold `clamp` to a result that WGSL does not allow. Fixes #4387.
