+++
category = "changes"
area = "hal"
+++

`Adapter::open` and the Vulkan `Adapter::open_with_callback` take a `queue_family` argument, an index into `AdapterInfo::queue_families`. Pass `0` to keep the previous behavior.
