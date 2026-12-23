+++
category = "bug-fixes"
area = "validation"
+++

Reject non-finite `lod_min_clamp` and `lod_max_clamp` in `create_sampler`, as the WebGPU spec requires. Native code passing `f32::INFINITY` as `lod_max_clamp` for "no clamp" now gets a validation error.
