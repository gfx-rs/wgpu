+++
category = "bug-fixes"
area = "validation"
+++

Validate `alpha_to_coverage_enabled` in render pipeline creation (multisample count > 1, fragment stage with a blendable alpha-channel color target 0, and incompatibility with fragment `@builtin(sample_mask)` output).
