+++
category = "deno-webgpu"
area = "general"
+++

`GPUInternalError` now has the message of the error; it used to be `undefined`. `createComputePipelineAsync()` and `createRenderPipelineAsync()` now reject with reason `"internal"` instead of `"validation"` when the failure is an internal error.
