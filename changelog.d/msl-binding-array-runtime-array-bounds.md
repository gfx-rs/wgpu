+++
category = "bug-fixes"
area = "naga"
+++

With the `ReadZeroSkipWrite` bounds check policy, the MSL backend checked an index into a runtime-sized array inside an element of a binding array of buffers against the length of the binding array, instead of the length of the runtime-sized array.
