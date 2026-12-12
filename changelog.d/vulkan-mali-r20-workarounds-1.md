+++
category = "bug-fixes"
area = "vulkan"
+++

Skip direct compute dispatches that have a zero dimension instead of passing them to the driver. Arm's proprietary Mali driver (seen with `r20p0` on a Mali-G52) stalled for about six seconds on each one and lost the device for `dispatch_workgroups(0, 0, 0)`, and Qualcomm's proprietary driver for the Adreno 540 hung.
