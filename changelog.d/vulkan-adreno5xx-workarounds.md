+++
category = "bug-fixes"
area = "vulkan"
+++

Work around two bugs in Qualcomm's proprietary driver for Adreno 5xx GPUs, such as on the Oculus Quest 1. Recording a draw or dispatch could crash when a shader used the length of a runtime-sized array, including for bounds checks; the sizes of storage buffer bindings are now passed in push constants there instead of using `OpArrayLength`. An indirect dispatch whose arguments were written by the GPU did not run if the shader read uniforms or immediates; compute shaders now always declare the `num_workgroups` builtin there.
