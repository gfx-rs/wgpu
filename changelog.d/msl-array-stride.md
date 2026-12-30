+++
category = "bug-fixes"
area = "metal"
+++

Fixed wrong offsets on Metal for arrays from GLSL and SPIR-V with a stride that is larger than the default, such as `float[3]` in a std140 block.
