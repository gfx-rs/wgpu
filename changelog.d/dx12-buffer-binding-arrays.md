+++
category = "added"
area = "dx12"
author = "finalpantasy"
+++

Added `Features::BUFFER_BINDING_ARRAY` on DX12. Partially bound buffer binding arrays are padded with null descriptors, and `max_binding_array_sampler_elements_per_shader_stage` is no longer capped at the 2048-entry sampler heap size.
