+++
category = "bug-fixes"
area = "naga"
+++

The WGSL front end now rejects indexing a struct, such as `s[0]`, which WGSL does not allow. Use a member access instead.
