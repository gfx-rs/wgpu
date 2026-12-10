+++
category = "added"
area = "general"
+++

Added `InstanceFlags::PER_DEVICE_ERROR_SCOPES`. With it, each device has a single stack of error scopes shared by all threads, as in the WebGPU spec, for a device used by one task at a time that may move between threads, such as on a work-stealing async runtime. Without it, error scopes stay thread-local. The flag isn't read from the environment.
