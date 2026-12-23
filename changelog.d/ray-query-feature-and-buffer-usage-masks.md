+++
category = "major"
+++

#### Ray-query feature and buffer-usage masks

- `EXPERIMENTAL_RAY_QUERY` moved from `FeaturesWGPU` to `FeaturesWebGPU`. The combined `Features::EXPERIMENTAL_RAY_QUERY` constant remains available, and `WEBGPU_FEATURE_RAY_QUERY` exposes its browser feature bit.
- `BLAS_INPUT` and `TLAS_INPUT` moved from `BufferUsagesWGPU` to `BufferUsagesWebGPU` (bits 10 and 11). `BufferUsagesWGPU` and the `buffer_usages_wgpu` field were removed; the combined `BufferUsages` constants remain available.
- The `experimental-ray-queries` Cargo feature enables the ray-query device feature and both buffer usage flags. `wgpu` enables it by default, and remoting consumers opt in explicitly.
- `BufferUsagesBits` now wraps `[u32; 1]` instead of `[u32; 2]`, and `BufferUsages::from_internal_flags` now takes only the browser usage mask.

The raw feature and buffer-usage encodings have changed, including their binary serialization. Ray queries remain experimental; moving their encoding to the browser-facing mask does not enable them in the Rust WebGPU backend.
