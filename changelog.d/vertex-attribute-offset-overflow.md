+++
category = "bug-fixes"
area = "validation"
+++

`Device::create_render_pipeline` no longer panics when a vertex attribute's `offset + format.size()` overflows `u64`; it reports an invalid vertex attribute offset instead. Vertex buffer and attribute stride errors now report strides over `u32::MAX` in full instead of truncating them.
