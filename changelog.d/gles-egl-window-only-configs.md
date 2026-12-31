+++
category = "bug-fixes"
area = "gles"
+++

Initialize the GL backend on EGL displays whose configs don't support pbuffers, such as WSLg's Wayland display. `EGL_PBUFFER_BIT` is now required only when wgpu has to create its dummy pbuffer (EGL < 1.5 without `EGL_KHR_surfaceless_context`).
