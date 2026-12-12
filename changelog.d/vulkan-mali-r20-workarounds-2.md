+++
category = "bug-fixes"
area = "vulkan"
+++

Clamp the reported `max_compute_workgroups_per_dimension` to the product of the three workgroup size limits. Arm's proprietary Mali driver (seen with `r20p0` on a Mali-G52) reports `u32::MAX`, which left no larger value for validation to reject.
