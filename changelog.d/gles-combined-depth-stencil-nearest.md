+++
category = "bug-fixes"
area = "gles"
+++

Reading the stencil aspect of a `Depth24PlusStencil8` or `Depth32FloatStencil8` texture in a shader now returns the stencil values on GL instead of zero.
