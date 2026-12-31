+++
category = "bug-fixes"
area = "naga"
+++

The SPIR-V backend now decorates the element struct of a binding array of uniform buffers with `Block`, and decorates an element struct shared by several binding arrays of buffers with `Block` only once. Both cases used to produce SPIR-V that fails validation.
