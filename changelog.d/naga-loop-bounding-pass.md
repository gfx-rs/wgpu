+++
category = "changes"
area = "naga"
+++

The SPIR-V, HLSL and MSL backends' `force_loop_bounding` option now runs one shared IR pass instead of each backend's own loop counter. The counter is the same, but SPIR-V now resets it each time a loop starts instead of once per function, and on HLSL and MSL it is checked after a loop's `continuing` block instead of before.
