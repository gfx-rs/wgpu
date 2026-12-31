+++
category = "bug-fixes"
area = "naga"
+++

Parse `--` in WGSL expressions as two minus signs (context-aware tokenization, e.g., `a--b` as `a - -b` and `--a` as `-(-a)`).
