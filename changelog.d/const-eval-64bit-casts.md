+++
category = "bug-fixes"
area = "naga"
+++

Allow constant expressions that convert `f64`, `i64` or `u64` values to other scalar types, such as `const a = i32(1li);`. These conversions were already accepted at runtime.
