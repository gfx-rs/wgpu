+++
category = "bug-fixes"
area = "vulkan"
+++

Re-enable the `VUID-StandaloneSpirv-None-10684` validation check in `wgpu-hal` now that Naga emits implicit-layout types for `Workgroup`, `TaskPayloadWorkgroupEXT`, and SPIR-V 1.5+ `Private`/`Function` variables.
