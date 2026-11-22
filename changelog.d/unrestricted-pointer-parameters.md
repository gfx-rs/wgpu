+++
category = "added"
area = "general"
+++

Support the WGSL `unrestricted_pointer_parameters` language extension: functions may take pointers in the `storage`, `uniform`, `workgroup`, `immediate` and `task_payload` address spaces. Where a backend cannot express such a call, or a pointer argument to part of a variable like `&a[i]`, the call is inlined.
