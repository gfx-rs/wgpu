+++
category = "bug-fixes"
area = "naga"
+++

On Intel GPUs on Metal, fix lost stores (or a shader compiler error) when storing to a dynamically indexed component of a `vecN<bool>`.
