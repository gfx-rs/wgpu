+++
category = "bug-fixes"
area = "metal"
+++

A BLAS geometry's `transform_buffer` is now read as the row-major 3x4 matrix wgpu documents. Metal read it as column-major 4x3, so a transformed geometry landed in the wrong place. Code that wrote column-major matrices on Metal to work around this must now write row-major ones, as on every other backend.
