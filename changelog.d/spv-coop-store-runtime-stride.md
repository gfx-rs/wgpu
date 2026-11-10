+++
category = "bug-fixes"
area = "naga"
+++

Fix a panic in the SPIR-V backend for WGSL `coopStore` and `coopStoreT` whose stride is not a constant: the stride was evaluated after the store that uses it.
