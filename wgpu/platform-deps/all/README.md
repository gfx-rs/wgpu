This is an internal helper crate of `wgpu`. Cargo features can't be target specific, so it
lets `wgpu` depend on `wgpu-core` and `wgpu-hal` only on native platforms with a backend enabled,
and on `naga` only on the web when SPIR-V or GLSL input is enabled.
