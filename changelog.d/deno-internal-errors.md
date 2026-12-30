+++
category = "deno-webgpu"
area = "general"
+++

Fixed `createComputePipelineAsync` and `createRenderPipelineAsync` always rejecting with the reason `"validation"`, and `GPUInternalError` having no message.
