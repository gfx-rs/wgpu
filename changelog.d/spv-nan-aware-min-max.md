+++
category = "bug-fixes"
area = "naga"
+++

The SPIR-V backend now writes `min`, `max` and `clamp` on floats as `NMin`, `NMax` and `NClamp`, so SPIR-V input that relies on their handling of NaN operands keeps it. Conversions from floats to integers now have a defined result for NaN.
