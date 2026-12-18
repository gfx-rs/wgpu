+++
category = "deno-webgpu"
area = "general"
+++

Fix `device.lost` never resolving after `device.destroy()` when a queue submission was still in flight. `cts_runner` then exited with status 0 and without reporting any result, as it did for `webgpu:api,operation,uncapturederror:iff_uncaptured:*`.
