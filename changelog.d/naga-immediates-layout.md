+++
category = "changes"
area = "naga"
+++

Validation now rejects immediates that do not obey the layout rules of the `storage` address space, such as a `float2` at offset 4. MSL and WGSL output read the wrong data for some of these.

This can break SPIR-V shaders from DXC, which makes such layouts by default. To fix them, add padding or reorder the members, or compile with `-fvk-use-gl-layout`. Then change the data that you give to `set_immediates` to match.
