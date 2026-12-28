+++
category = "bug-fixes"
area = "naga"
+++

The WGSL front end rejects `subgroupBallot()` without a predicate, which WGSL does not allow; use `subgroupBallot(true)` instead. The `predicate` of `Statement::SubgroupBallot` is no longer optional, and the SPIR-V front end now keeps the predicate of `OpGroupNonUniformBallot` even when it is the constant `true`.
