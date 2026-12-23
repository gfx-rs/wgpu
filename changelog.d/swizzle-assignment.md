+++
category = "added"
area = "naga"
+++

Implement the [`swizzle_assignment`](https://www.w3.org/TR/WGSL/#language_extension-swizzle_assignment) WGSL language extension, which allows assigning to a swizzle of a vector in memory, such as `v.xz = vec2(1, 2);` or `p.yx += d;`. Swizzles of swizzles, and single components or indices of a swizzle, can be assigned to as well.
