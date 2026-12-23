+++
category = "added"
area = "general"
author = "abdymazhit"
+++

Added `Device::create_render_pipeline_async` and `Device::create_compute_pipeline_async`, which map to `createRenderPipelineAsync()`/`createComputePipelineAsync()` on WebGPU. Errors are returned through the future instead of the error scope. On native backends the returned future is already resolved. Resolves [#3794](https://github.com/gfx-rs/wgpu/issues/3794).

**Breaking for custom backends:** Implementations of `DeviceInterface` must implement `create_render_pipeline_async` and `create_compute_pipeline_async`.
