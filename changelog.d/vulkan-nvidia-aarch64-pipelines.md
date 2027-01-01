+++
category = "bug-fixes"
area = "vulkan"
+++

Fixed a rare crash inside NVIDIA's proprietary driver on AArch64 when several threads create pipelines at once. Pipelines are now created one at a time on that driver.
