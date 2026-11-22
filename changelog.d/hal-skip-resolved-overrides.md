+++
category = "changes"
area = "hal"
+++

`wgpu_hal::NagaShader` has a new `overrides_resolved` field. Set it to `true` only for a module already processed with `process_overrides`, and use empty stage constants with it, so hal doesn't process it again.
