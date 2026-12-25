+++
category = "bug-fixes"
area = "gles"
+++

Fix desktop GL not reporting float formats as renderable, nor `FLOAT32_FILTERABLE`, in a core profile. OpenGL ES now reports `FLOAT32_FILTERABLE` only with `GL_OES_texture_float_linear`.
