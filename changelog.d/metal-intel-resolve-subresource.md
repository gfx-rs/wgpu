+++
category = "bug-fixes"
area = "metal"
+++

On Intel GPUs, fix multisample resolves into a mip level or array layer other than the first, which wrote nothing or wrote to the wrong place.
