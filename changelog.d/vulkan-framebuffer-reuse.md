+++
category = "performance"
area = "vulkan"
+++

Keep framebuffers across command encoder resets instead of recreating them every time a command encoder is reused. On Adreno, this halves `CommandEncoder::finish` time for a stereo render loop.
