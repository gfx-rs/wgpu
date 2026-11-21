+++
category = "bug-fixes"
area = "naga"
+++

The WGSL backend now emits `enable wgpu_ray_query;` and `enable wgpu_ray_query_vertex_return;` when a module needs them, and no longer emits `enable wgpu_ray_tracing_pipeline;` for every `acceleration_structure`.
