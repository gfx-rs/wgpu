+++
category = "bug-fixes"
area = "gles"
+++

Fix non-sRGB WebGL2 surfaces being clipped to the last render pass's scissor rect during presentation, leaving the rest of the canvas transparent.
