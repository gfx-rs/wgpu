+++
category = "bug-fixes"
area = "naga"
pr = 11131
author = "matthargett"
+++

Stop marking multisampled depth textures as depth images in SPIR-V (the `Depth` operand of `OpTypeImage`). Arm's proprietary Mali driver (seen with `r20p0` on a Mali-G52) failed to create any pipeline whose shader declares a `texture_depth_multisampled_2d`.
