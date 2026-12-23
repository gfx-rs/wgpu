+++
category = "bug-fixes"
area = "naga"
+++

In SPIR-V output, index a global that naga wraps in a struct (such as a `var<uniform>` of matrix type) with a single `OpAccessChain`. Qualcomm's Adreno drivers returned the wrong column for a chain whose base was another chain.
