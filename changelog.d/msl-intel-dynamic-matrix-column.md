+++
category = "bug-fixes"
area = "naga"
+++

On Intel GPUs on Metal, fix wrong values when reading a dynamically indexed column of a `matCx3<f32>` that was copied into a local variable or `let`.
