+++
category = "changes"
area = "general"
+++

On native, `wgpu-core` and `wgpu-hal` are now only compiled when a backend feature is enabled, so `wgpu` can be built for custom backends without them or `naga`. If you turn off default features and use `wgpu::wgc`, `wgpu::hal`, `wgpu::naga` or the `from_core`/`as_hal` APIs, enable a backend feature such as `noop` or `vulkan`.
