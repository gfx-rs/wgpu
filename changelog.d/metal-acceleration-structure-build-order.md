+++
category = "bug-fixes"
area = "metal"
+++

Order acceleration structure builds on the same queue, including across command encoders and submissions. A TLAS build could read a BLAS that was still being built, so rays missed its geometry.
