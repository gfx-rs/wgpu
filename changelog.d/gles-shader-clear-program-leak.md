+++
category = "bug-fixes"
area = "gles"
+++

Fix each device leaking a shader program on Skylake-era Intel GPUs with Mesa, where sRGB clears are done with a shader.
