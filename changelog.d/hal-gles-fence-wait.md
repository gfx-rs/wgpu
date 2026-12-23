+++
category = "changes"
area = "hal"
+++

`gles::Fence::wait` takes the `AdapterContext` in place of a `&glow::Context`, and its timeout as `Option<Duration>`, like `Device::wait`, in place of nanoseconds.
