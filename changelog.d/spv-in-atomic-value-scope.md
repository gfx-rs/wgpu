+++
category = "bug-fixes"
area = "naga"
+++

Fixed SPIR-V atomics and multisampled image loads using a value from a loop after the loop. Atomics failed validation, and image loads produced invalid WGSL.
