+++
category = "bug-fixes"
area = "metal"
+++

Count occlusion query sets in `HalCounters::query_sets`. Only timestamp query sets were counted, while destroying either kind decremented the counter.
