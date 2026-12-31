+++
category = "bug-fixes"
area = "naga"
+++

Fixed MSL output that read or wrote the wrong data for a struct member that directly follows a `vec3<i64>` or `vec3<u64>`.
