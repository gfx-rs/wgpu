+++
category = "bug-fixes"
area = "webgpu"
+++

The WebGPU backend destroys buffers and textures when they are dropped and nothing still uses them, instead of waiting for the browser's garbage collector. Raw handles from `as_webgpu()` are destroyed with the wgpu object they came from.
