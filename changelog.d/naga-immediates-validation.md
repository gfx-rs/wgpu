+++
category = "bug-fixes"
area = "naga"
+++

`ptr<immediate, T>` is now an error if `T` cannot be the type of an immediate, and `&x` is now valid for an immediate `x` that the shader does not read.
