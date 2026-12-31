+++
category = "added"
area = "naga"
+++

The SPIR-V, HLSL, MSL and GLSL backends' `Options` have a new `passes: naga::back::PassOptions` field. Set `PassOptions::compact` to remove everything the entry points don't use before writing, so output doesn't depend on unused items. It is off by default.
