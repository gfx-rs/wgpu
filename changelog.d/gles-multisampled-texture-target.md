+++
category = "bug-fixes"
area = "gles"
+++

Fix multisampled textures having no storage on desktop GL 4.3+ and GLES 3.1+ when created with usages besides `RENDER_ATTACHMENT`, such as `TEXTURE_BINDING`. Rendering to them had no effect, and `textureLoad` from them returned black.
