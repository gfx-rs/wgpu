+++
category = "bug-fixes"
area = "dx12"
+++

Put acceleration structure build inputs in the `NON_PIXEL_SHADER_RESOURCE` state instead of `COMMON`. Writing to a build input later in the same command buffer caused a D3D12 validation error.
