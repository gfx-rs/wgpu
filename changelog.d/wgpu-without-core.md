+++
category = "changes"
area = "general"
+++

On native, `wgpu-core` and `wgpu-hal` are now only compiled when a backend feature is enabled, so `wgpu` can be built for custom backends without them or `naga`.

This breaks native users of `default-features = false` without a backend feature: `wgpu::wgc`, `wgpu::hal`, `wgpu::naga` (unless `naga-ir` is enabled) and the `from_core`/`as_core`/`from_hal`/`as_hal` APIs are no longer available. Enable a backend feature such as `noop` or `vulkan` to get them back.

Native builds without a backend no longer pull in `naga` for the `spirv` and `glsl` features. On Emscripten, these features no longer expose `wgpu::naga` unless `gles` (or another `wgpu-core` backend) or `naga-ir` is enabled.

`ShaderStage`, needed for `ShaderSource::Glsl`, is now available as `wgpu::ShaderStage`.
