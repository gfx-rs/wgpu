+++
category = "bug-fixes"
area = "metal"
+++

Fix `CommandEncoder::resolve_query_set` on Apple GPUs sometimes writing zero or stale values for the timestamps of earlier passes.
