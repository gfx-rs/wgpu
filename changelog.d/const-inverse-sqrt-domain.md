+++
category = "bug-fixes"
area = "naga"
+++

Constant and override evaluation of `inverseSqrt` now reports an error for arguments less than or equal to zero, instead of returning infinity or NaN.
