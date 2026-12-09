+++
category = "bug-fixes"
area = "naga"
+++

Return a validation error instead of panicking in `Validator::validate` when a `Statement::Call` targets a function that does not precede the caller (e.g. recursive or forward calls to `void` functions).
