+++
category = "bug-fixes"
area = "metal"
+++

Fix `Features::EXPERIMENTAL_MESH_SHADER_MULTIVIEW` being unusable because `Limits::max_mesh_multiview_view_count` was reported as 0.
