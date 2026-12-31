+++
category = "added"
area = "metal"
+++

Support `Features::SELECTIVE_MULTIVIEW` on Metal. Naga's MSL backend has a new `PipelineOptions::multiview_mask`, used to map `@builtin(view_index)` to the array layer index.
