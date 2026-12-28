+++
category = "added"
area = "naga"
+++

Add the `rayQueryGetCurrentTMax` WGSL function, which returns the `t` of the committed hit of a ray query, or its `t_max` if there is none, while the query is still in progress. It is supported by the SPIR-V, HLSL and Metal backends.
