+++
category = "bug-fixes"
area = "gles"
+++

The shader-based clear for sRGB targets on Intel GPUs is now used only on Mesa older than 22.0, as newer versions don't have the bug it works around.
