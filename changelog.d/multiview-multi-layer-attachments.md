+++
category = "bug-fixes"
area = "validation"
+++

Render passes with attachments that have more than one array layer now require a `multiview_mask`. Zero-initialization of multiview attachments now accounts for every layer: a `StoreOp::Discard` previously reset only the first layer, and a clear marked layers outside the mask as initialized, exposing uninitialized memory (fixes [#9620](https://github.com/gfx-rs/wgpu/issues/9620)).
