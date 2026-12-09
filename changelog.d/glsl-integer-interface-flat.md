+++
category = "bug-fixes"
area = "naga"
+++

GLSL integer inputs and outputs without `flat` get flat interpolation. Before, only array elements and block members did.
