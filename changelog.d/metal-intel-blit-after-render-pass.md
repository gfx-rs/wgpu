+++
category = "bug-fixes"
area = "metal"
+++

On Intel GPUs, fix copies out of a stencil texture that directly follow a render pass reading what the texture held before the pass.
