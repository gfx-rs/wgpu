+++
category = "bug-fixes"
area = "general"
+++

`Device::create_pipeline_layout` and `Device::create_render_pipeline` on native no longer panic when given more bind group layouts or vertex buffers than `wgpu` supports; they report a validation error instead.
