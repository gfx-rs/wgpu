+++
category = "bug-fixes"
area = "validation"
+++

Validate the draws of `multi_draw_indirect_count` and `multi_draw_indexed_indirect_count`, as for `multi_draw_indirect`, and skip draws that are out of bounds or have a nonzero first instance without `Features::INDIRECT_FIRST_INSTANCE`. On DX12, count draws now also update `@builtin(vertex_index)` and `@builtin(instance_index)` with their first vertex and instance.
