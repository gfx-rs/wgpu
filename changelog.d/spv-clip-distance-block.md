+++
category = "bug-fixes"
area = "naga"
+++

In SPIR-V output, declare vertex `@builtin(clip_distances)` as the member of an output block, as glslang does. Qualcomm's Adreno drivers ignored clip distances declared on a plain output variable, so nothing was clipped.
