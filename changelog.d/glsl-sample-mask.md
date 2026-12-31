+++
category = "bug-fixes"
area = "naga"
+++

Fix GLSL output of the `sample_mask` and `sample_index` built-ins: index the `gl_SampleMaskIn` and `gl_SampleMask` arrays and convert between `int` and `uint`.
