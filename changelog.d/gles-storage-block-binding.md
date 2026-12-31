+++
category = "bug-fixes"
area = "gles"
+++

Bind storage blocks with `glShaderStorageBlockBinding` on GL contexts without shader binding layouts (GL 4.0-4.2 with `GL_ARB_shader_storage_buffer_object`), instead of failing every pipeline that uses a storage buffer with `DeviceError::Lost`.
