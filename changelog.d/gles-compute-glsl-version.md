+++
category = "bug-fixes"
area = "gles"
+++

Compute shaders and storage buffers are no longer reported on OpenGL versions whose GLSL is too old for them. `request_device` failed there with `Parent device is lost` (#8799), and every texture was read from unit 0 (#11427).
