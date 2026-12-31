+++
category = "bug-fixes"
area = "general"
+++

When a device is lost or destroyed, `Device::poll` now completes pending `Queue::on_submitted_work_done` callbacks, fails pending `map_async` calls, and invokes the device-lost callback immediately without waiting for in-flight submissions to drain, and no longer panics when a fence query reports device loss.
