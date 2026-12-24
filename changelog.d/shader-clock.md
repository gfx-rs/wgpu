+++
category = "added"
area = "general"
+++

Added `Features::SHADER_SUBGROUP_CLOCK` (Vulkan, GLES), for timing how long parts of a shader take to run, e.g. to make a heatmap of which pixels are expensive. Add `enable wgpu_shader_clock;` to the shader, call `readSubgroupClock()` before and after the code to measure, and subtract the results.
