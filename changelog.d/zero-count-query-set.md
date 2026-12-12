+++
category = "bug-fixes"
area = "validation"
+++

Creating a query set with a `count` of zero is now allowed, as WebGPU requires. It used to fail with a validation error.
