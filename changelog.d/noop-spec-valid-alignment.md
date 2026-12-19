+++
category = "bug-fixes"
area = "general"
+++

`Limits::unlimited()` now sets `min_uniform_buffer_offset_alignment` and `min_storage_buffer_offset_alignment` to 32, the smallest value allowed by WebGPU, instead of 1. This fixes the noop backend reporting spec-invalid limits.
