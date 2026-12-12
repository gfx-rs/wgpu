+++
category = "bug-fixes"
area = "naga"
+++

Constant and override evaluation of `fma` now reports an error when the result overflows, instead of returning infinity.
