+++
category = "bug-fixes"
area = "naga"
+++

In the GLSL frontend, order functions callee-before-caller so valid forward-declared prototypes validate cleanly, and reject recursion (including in unreachable code) during parsing instead of silently accepting unreachable `void` recursion, panicking during validation, or reporting an IR handle error.
