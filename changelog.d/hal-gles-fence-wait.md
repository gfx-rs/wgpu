+++
category = "changes"
area = "hal"
+++

`gles::Fence::wait` takes its timeout as `Option<Duration>`, like `Device::wait`, in place of nanoseconds.
