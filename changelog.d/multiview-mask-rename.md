+++
category = "changes"
area = "general"
+++

`MeshPipelineDescriptor::multiview` and `RenderBundleEncoderDescriptor::multiview` have been renamed to `multiview_mask`, matching `RenderPipelineDescriptor` and `RenderPassDescriptor`. They were already treated as masks, but were documented as layer counts.
