+++
category = "bug-fixes"
area = "vulkan"
+++

On Qualcomm Adreno GPUs, `clear_buffer` and buffer zero-initialization now always clear the requested bytes and only those. The driver's `vkCmdFillBuffer` skipped some ranges, wrote outside others, and failed the command buffer for ranges past 512 MiB, so wgpu now clears by copying from a zeroed buffer.
