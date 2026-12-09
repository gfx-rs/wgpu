+++
category = "bug-fixes"
area = "validation"
+++

Occlusion queries, pipeline statistics queries, and timestamps written inside a multiview render pass now use one query slot per view. Previously, on Vulkan, they could overwrite other queries or write past the end of the query set.
