+++
category = "bug-fixes"
area = "dx12"
+++

Fixed a panic in pipeline creation when the shader module declares a `var<immediate>` that no entry point uses.
