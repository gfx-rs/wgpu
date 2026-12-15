+++
category = "bug-fixes"
area = "gles"
pr = 11243
author = "atorcam102"
+++

`draw_indexed` with a non-zero `base_vertex`, in a render pass or a render bundle, now fails validation on adapters without `DownlevelFlags::BASE_VERTEX` (WebGL2, OpenGL ES 3.0 and 3.1). Previously the draw reached the backend, and on WebGL2 it panicked in `glow`.
