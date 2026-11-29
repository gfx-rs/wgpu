+++
category = "bug-fixes"
area = "dx12"
+++

Report device removal during pipeline creation as a lost device instead of an internal pipeline error. The internal error of a pipeline the driver rejects now names the D3D12 call.
