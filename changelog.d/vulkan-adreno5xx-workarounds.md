+++
category = "bug-fixes"
area = "vulkan"
+++

Work around two bugs in Qualcomm's proprietary driver for Adreno 5xx GPUs, such as on the Oculus Quest 1. Recording a draw or dispatch could crash when a shader used the length of a runtime-sized array, including for bounds checks; the sizes of storage buffer bindings are now passed in push constants there instead of using `OpArrayLength`. An indirect dispatch whose arguments an earlier dispatch in the same command buffer wrote, as wgpu's indirect validation does, ran with the previous arguments (zero workgroups the first time); compute shaders now always declare the `num_workgroups` builtin there.
