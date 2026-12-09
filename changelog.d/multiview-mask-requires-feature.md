+++
category = "bug-fixes"
area = "validation"
+++

Render passes with a `multiview_mask` now require `Features::MULTIVIEW`, even when the attachments have a single layer. Fixed a panic in debug builds when a multiview mask has all 32 bits set. Render and mesh pipelines now reject a `multiview_mask` whose highest bit is not below `Limits::max_multiview_view_count`.
