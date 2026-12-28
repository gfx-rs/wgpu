+++
category = "bug-fixes"
area = "dx12"
+++

Fix D3D12 debug layer messages being silently dropped instead of logged. Since v25, validation errors were not reported, even with `InstanceFlags::VALIDATION`.
