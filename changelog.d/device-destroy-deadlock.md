+++
category = "bug-fixes"
area = "general"
+++

Fixed `Device::destroy` deadlocking if another thread dropped the last handle to one of the device's buffers at the same time.
