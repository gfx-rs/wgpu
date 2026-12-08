+++
category = "changes"
area = "naga"
+++

The GLSL backend now gives uniform blocks that contain `matCx2<f32>` matrices the std140-compatible type names `*_std140_*`, so their block names change, e.g. `S_block_0Fragment` becomes `S_std140_block_0Fragment`. Code that hard-codes GLSL uniform block names needs updating.
