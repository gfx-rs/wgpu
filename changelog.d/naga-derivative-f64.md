+++
category = "bug-fixes"
area = "naga"
+++

Naga now rejects derivative operations such as `dpdx` and `fwidth` on `f64` values. These operations previously produced invalid SPIR-V.
