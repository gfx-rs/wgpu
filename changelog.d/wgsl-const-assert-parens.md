+++
category = "bug-fixes"
area = "naga"
+++

Fix WGSL `const_assert` rejecting parenthesized subexpressions like `const_assert (a & 1) == 0;`.
