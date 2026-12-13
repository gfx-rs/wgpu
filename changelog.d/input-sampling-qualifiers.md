+++
category = "bug-fixes"
area = "naga"
+++

The GLSL and SPIR-V front ends keep `centroid` and `sample` on inputs and outputs that have no interpolation qualifier. Before, these became `center`.
