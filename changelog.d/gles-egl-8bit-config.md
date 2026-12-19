+++
category = "bug-fixes"
area = "gles"
pr = 10981
author = "Victorbs-01"
+++

Prefer an EGL config with 8 bits per color channel when choosing the GLES framebuffer configuration, so drivers that list an RGB565 config first (e.g. SwiftShader on the Android 11 emulator) no longer quantize presented colors.
