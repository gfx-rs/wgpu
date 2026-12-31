+++
category = "bug-fixes"
area = "general"
+++

Fix `Buffer::map_async` sometimes returning a reused buffer's previous contents on Vulkan (seen on NVIDIA GB10), by recording the transition to `MAP_READ` at the end of the submission.
