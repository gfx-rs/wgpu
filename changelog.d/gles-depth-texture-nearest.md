+++
category = "bug-fixes"
area = "gles"
+++

Create depth textures with `NEAREST` filtering, as already done for other formats GLES cannot filter. With the default `LINEAR` filters a depth texture was incomplete under WebGL2, and `textureLoad` from it always returned zero.
