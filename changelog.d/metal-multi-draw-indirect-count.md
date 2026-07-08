+++
category = "added"
area = "metal"
+++

Expose `MULTI_DRAW_INDIRECT_COUNT` on Metal when indirect command buffers are supported. `multi_draw_*_indirect_count` executes through a GPU-generated indirect command buffer with a GPU-clamped execution range; draws recorded with a pipeline that can't execute inside an ICB fall back to a series of indirect draws over GPU-clamped arguments. The draw count is never read by the CPU. ICB commands are generated only up to the clamped count, and execution-range buffers are pooled with their ICB after GPU completion.
