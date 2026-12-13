+++
category = "bug-fixes"
area = "naga"
+++

Reject `Expression::Load` of non-copyable types (such as structs or arrays containing atomics, or ray queries) during IR validation instead of panicking in backends.
