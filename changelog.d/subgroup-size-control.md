+++
category = "added"
area = "vulkan"
+++

Added `PassthroughShaderEntryPoint::subgroup_size` to require full subgroups or a fixed subgroup size, behind the new `Features::SUBGROUP_SIZE_CONTROL`. `PassthroughShaderEntryPoint` now implements `Default`, so set the fields you need and use `..Default::default()` for the rest.
