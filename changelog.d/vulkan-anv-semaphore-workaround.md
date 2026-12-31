+++
category = "changes"
area = "vulkan"
+++

Removed a workaround for a bug in semaphore handling in Mesa ANV drivers before version 22.0. Using `wgpu` with these very old Mesa drivers may once again result in a hang.
