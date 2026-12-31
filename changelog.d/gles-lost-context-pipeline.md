+++
category = "bug-fixes"
area = "gles"
+++

Pipeline creation no longer panics when a shader or program object cannot be created, as happens in some browsers once the WebGL2 context is lost. The device is lost instead.
