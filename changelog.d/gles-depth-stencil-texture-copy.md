+++
category = "bug-fixes"
area = "gles"
+++

Copying a depth or stencil texture to another texture now works on the GL and WebGL backends. It previously failed with `GL_INVALID_FRAMEBUFFER_OPERATION`, leaving the destination unchanged (#8995).
