+++
category = "bug-fixes"
area = "general"
+++

Adapters requested with `apply_limit_buckets` that have `Features::IMMEDIATES` now have a `max_immediate_size` of 64 instead of 0.
