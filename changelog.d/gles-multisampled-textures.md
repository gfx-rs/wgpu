+++
category = "bug-fixes"
area = "gles"
+++

Fixed creating multisampled textures with usages other than render attachment, which used the `GL_TEXTURE_2D` target instead of `GL_TEXTURE_2D_MULTISAMPLE`.
