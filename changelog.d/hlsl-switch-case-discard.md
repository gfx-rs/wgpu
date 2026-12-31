+++
category = "bug-fixes"
area = "naga"
+++

HLSL output adds a `break` after a `switch` case that ends with `discard`. FXC rejected such shaders with "non-empty case statements must have break or return".
