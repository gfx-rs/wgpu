+++
category = "bug-fixes"
area = "naga"
+++

Fix wrong values, and a panic or invalid shader code, in the HLSL and GLSL backends when a loop's `continuing` block or `break if` uses a value computed in the loop body.
