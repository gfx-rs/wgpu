+++
category = "bug-fixes"
area = "naga"
+++

The SPIR-V frontend now preserves the results of float comparisons for NaN operands: unordered comparisons `OpFUnord*` are true, and `OpFOrdNotEqual` is false. For example, `OpFUnordNotEqual %x %x` is now true if `%x` is NaN.
