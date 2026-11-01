+++
category = "changes"
area = "naga"
+++

The MSL backend now declares workgroup variables as `threadgroup` variables inside the entry point instead of passing them as entry point arguments, so it is no longer necessary to call `setThreadgroupMemoryLength` when using Naga-generated MSL.
