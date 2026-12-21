+++
category = "bug-fixes"
area = "naga"
+++

Harden Naga cooperative matrix validation: `coopLoad`/`coopStore` now reject `function`, `private`, `uniform`, and non-array pointers as well as invalid strides; non-`Private` cooperative globals, `f16` matrices without `SHADER_FLOAT16`, `coop_mat * coop_mat`, and non-compute cooperative uses are also rejected. Also flush pending expressions before `coopStore` in WGSL input and emit missing `enable f16;` / `enable wgpu_cooperative_matrix;` directives in WGSL output.
