+++
category = "added"
area = "general"
+++

Custom backends can now construct `CreateSurfaceError` and `MapRangeError` values with `from_message` (available with the `custom` feature), matching the existing `RequestDeviceError::from_message`. Previously these error types could not be constructed outside wgpu, so custom backends were unable to report failures from trait methods returning them (see #8849).
