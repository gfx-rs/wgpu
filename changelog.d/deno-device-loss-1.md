+++
category = "deno-webgpu"
area = "general"
+++

Fix panics when a device is lost: `mapAsync()` and `onSubmittedWorkDone()` unwrapped the result of polling the device, and the task that resolves `device.lost` unwrapped a resolver that the device's finalizer may already have removed.
