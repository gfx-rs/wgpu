+++
category = "added"
area = "naga"
+++

Add `coop_mat8x16` and `coop_mat16x8`, named columns-first like `matCxR`. `coopMultiplyAdd` requires A and B to share a component type and the operands to be shaped K×M, N×K, and N×M. Shader validation accepts only the configurations reported by `Adapter::cooperative_matrix_properties`.
