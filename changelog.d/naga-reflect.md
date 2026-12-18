+++
category = "added"
area = "naga"
+++

Add `naga::reflect::reflect`, which describes a validated module's types, bound resources, overrides, and per-entry-point interface (inputs, outputs, used resources, workgroup size, and more). The result types live in `naga_types::reflect` and are serializable. wgpu-core now builds its pipeline validation interface from this.
