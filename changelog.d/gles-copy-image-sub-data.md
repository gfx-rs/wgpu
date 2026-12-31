+++
category = "bug-fixes"
area = "gles"
+++

Copying between textures now uses `glCopyImageSubData` where OpenGL supports it. Compressed textures can be copied there, and copies are much faster on NVIDIA.
