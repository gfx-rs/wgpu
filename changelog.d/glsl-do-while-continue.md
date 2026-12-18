+++
category = "bug-fixes"
area = "naga"
+++

Fixed `continue` skipping the condition of a `do`-`while` loop in the GLSL frontend, which made loops whose body ends in `continue` never exit.
