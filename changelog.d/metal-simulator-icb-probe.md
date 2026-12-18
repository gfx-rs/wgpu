+++
category = "bug-fixes"
area = "metal"
+++

Skip the render indirect-command-buffer probe on the iOS, tvOS and visionOS Simulator, whose Metal aborts in `newIndirectCommandBufferWithDescriptor` instead of failing it, so requesting a device no longer crashes there.
