+++
category = "bug-fixes"
area = "naga"
+++

The WGSL front end now rejects redeclaring a `for` loop's initializer variable in the loop body, as in `for (var i = 0; i < 4; i++) { var i = 1; }`. WGSL does not allow it, because both declarations end at the end of the loop body.
