+++
category = "added"
area = "general"
+++

Added `wgpu_types::INDIRECT_BUFFER_OFFSET_ALIGNMENT` naming the required 4-byte alignment of indirect-argument buffer offsets, and validate that the count-buffer offset in `multi_draw_*_indirect_count` honors it.
