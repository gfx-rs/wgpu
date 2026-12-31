+++
category = "added"
area = "gles"
+++

Added support for `Features::EXTERNAL_TEXTURE` on OpenGL ES 3.0+ via `GL_OES_EGL_image_external_essl3`, `wgpu_hal::gles::Device::texture_from_raw_external_oes`, and `GlClientApi` on `GlBackendOptions` to select the EGL client API.
