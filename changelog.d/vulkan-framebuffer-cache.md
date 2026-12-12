+++
category = "performance"
area = "vulkan"
+++

Keep the framebuffers of render passes that are recorded again, instead of creating and destroying one for every render pass in every frame. With PowerVR's proprietary driver, as on TI's AM62P, that took about 1.6 ms of CPU time per render pass.
