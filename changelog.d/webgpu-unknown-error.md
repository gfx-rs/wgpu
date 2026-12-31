+++
category = "bug-fixes"
area = "webgpu"
+++

Report unrecognized WebGPU errors as `Error::Internal` with the browser’s message instead of panicking in error scopes and uncaptured error handlers.
