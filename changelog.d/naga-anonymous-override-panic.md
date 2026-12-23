+++
category = "bug-fixes"
area = "naga"
+++

Fix a panic in `process_overrides` when the anonymous override created for an array size expression comes before another override that an expression refers to.
