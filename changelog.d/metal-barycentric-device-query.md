+++
category = "bug-fixes"
area = "metal"
+++

Stop offering `SHADER_BARYCENTRICS` on Mac GPUs that report they lack it, such as the Intel Iris Plus 655, where the builtin read as zero.
