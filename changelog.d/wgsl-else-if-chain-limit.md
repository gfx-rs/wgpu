+++
category = "bug-fixes"
area = "naga"
+++

[wgsl-in] Fixed a stack overflow on long `else if` chains. Each `else if` now counts towards the brace nesting limit of 127.
