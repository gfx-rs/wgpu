+++
category = "changes"
area = "naga"
+++

`AddressSpace`, `BuiltIn`, `Scalar`, `ScalarKind`, `VectorSize`, `Interpolation`, `Sampling`, `ImageDimension`, `ImageClass`, `StorageFormat`, `StorageAccess`, `MeshOutputTopology`, `ImmediateUsage`, and `ImmediateSlots` are now defined in `naga-types` and re-exported from `naga`. `Scalar::to_inner_scalar`/`to_inner_vector`/`to_inner_atomic` moved to the `naga::proc::ScalarExt` trait, and `ImmediateUsage::from_type`/`ImmediateSlots::from_type` to `naga::valid::ImmediateUsageExt`/`ImmediateSlotsExt`.
