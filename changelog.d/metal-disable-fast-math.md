+++
category = "bug-fixes"
area = "metal"
+++

By default, Metal shaders are now compiled in the most performant available math mode that preserves infinities and NaNs. Previously, fast math mode was used everywhere. Use the new `ShaderRuntimeChecks::preserve_non_finite_floats` flag or the existing `ShaderRuntimeChecks::unchecked()` to opt out, if needed.
