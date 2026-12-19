+++
category = "bug-fixes"
area = "naga"
+++

On Metal, the level of detail passed to `textureDimensions` is now bounds-checked according to the `image_load` bounds check policy. Resolves [#4382](https://github.com/gfx-rs/wgpu/issues/4382).
