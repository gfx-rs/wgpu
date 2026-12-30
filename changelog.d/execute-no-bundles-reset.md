+++
category = "bug-fixes"
area = "validation"
+++

`RenderPass::execute_bundles` now clears the pipeline, bind groups, immediates, and vertex and index buffers when it is given no bundles, as the WebGPU spec requires.
