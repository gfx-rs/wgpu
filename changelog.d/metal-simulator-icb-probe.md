+++
category = "bug-fixes"
area = "metal"
+++

Skip the render indirect command buffer probe on the iOS, tvOS and visionOS Simulator. The Simulator does not support indirect command buffers and aborts the process in `newIndirectCommandBufferWithDescriptor:maxCommandCount:options:`, so opening an adapter there crashed instead of falling back to the per-draw path.
