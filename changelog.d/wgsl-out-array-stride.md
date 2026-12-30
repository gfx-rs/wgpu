+++
category = "bug-fixes"
area = "naga"
+++

WGSL output now keeps array strides that are larger than the default, such as `float[3]` in a std140 block.
