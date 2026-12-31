+++
category = "bug-fixes"
area = "naga"
+++

Fixed a Metal compile error for shaders that pass a pointer to a `vec3` struct member to a function, when the next member directly follows the vector.
