+++
category = "bug-fixes"
area = "naga"
+++

On Qualcomm Adreno GPUs, depth comparison sampling (`textureSampleCompare` and `textureSampleCompareLevel`) now uses the depth reference when the coordinate is a constant or comes from a uniform buffer. SPIR-V output now also repeats the depth reference after the coordinate, as glslang does.
