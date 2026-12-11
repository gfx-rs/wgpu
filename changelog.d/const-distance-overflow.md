+++
category = "bug-fixes"
area = "naga"
+++

Constant and override evaluation of `distance` now reports an error when `a - b` overflows, or, for vectors, when the sum of its squared components does, instead of returning infinity.
