+++
category = "bug-fixes"
area = "naga"
+++

Emit undecorated implicit-layout array and struct types for SPIR-V `Workgroup` and `TaskPayloadWorkgroupEXT` variables, and for `Private` and `Function` variables in SPIR-V 1.5 and later, fixing `VUID-StandaloneSpirv-None-10684` validation failures while preserving explicit buffer layouts. Resolves [#7696](https://github.com/gfx-rs/wgpu/issues/7696).
