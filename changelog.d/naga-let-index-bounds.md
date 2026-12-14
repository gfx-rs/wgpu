+++
category = "bug-fixes"
area = "naga"
+++

Accept out-of-bounds indices bound by WGSL `let`, which are not const-expressions, and apply the bounds check policy to them at runtime. Back ends no longer assume that an index known at translation time is in bounds.
