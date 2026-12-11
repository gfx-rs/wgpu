+++
category = "bug-fixes"
area = "naga"
+++

Report a WGSL error that points at the attributes, instead of an internal error with no source location, when `@group` and `@binding` are followed by a declaration other than `var`.
