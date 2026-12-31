+++
category = "bug-fixes"
area = "metal"
+++

On iOS and tvOS older than 17, invocations now see the workgroup variable writes of other invocations after a `workgroupBarrier()`. The Metal compiler there reused the values loaded before the barrier.
