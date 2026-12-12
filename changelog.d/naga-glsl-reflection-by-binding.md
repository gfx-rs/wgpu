+++
category = "changes"
area = "naga"
+++

The GLSL backend's `ReflectionInfo` now reports resources by binding instead of `Handle<GlobalVariable>`, so it stays valid if the module is compacted before writing. `uniforms` is now a `Vec<BufferMapping>`, and `TextureMapping` carries a `GlobalResource` (binding and name) for the texture and sampler, plus the image's type.
