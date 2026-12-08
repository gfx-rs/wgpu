+++
category = "bug-fixes"
area = "general"
+++

When the backend reports the device lost while `Device::poll` queries submission progress, `Device::poll` no longer panics. It completes pending `Queue::on_submitted_work_done` callbacks and fails pending `map_async` calls with an error.
