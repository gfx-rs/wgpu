+++
category = "bug-fixes"
area = "naga"
+++

On Intel GPUs on Metal, fix garbage output when a fragment shader writes `@builtin(primitive_index)` unchanged to an integer color target.
