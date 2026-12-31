/*!
## Feature flags
*/
#![doc = document_features::document_features!()]
/*!

### Feature Aliases

These features aren't actually features on the crate itself, but a convenient shorthand for
complicated cases.

- **`wgpu_core`** --- Enabled when `wgpu-core` is used.
  On native platforms, that is when any backend feature other than `webgpu` and `custom` is enabled,
  even one the platform doesn't support.
  On WebAssembly, it is when a backend that runs on `wgpu-core` is enabled, such as `webgl`, `noop`,
  or `gles` on Emscripten.
- **`naga`** --- Enabled when `naga-ir` is enabled, or when `glsl` or `spirv` input is enabled on the web
  (not Emscripten). `wgpu::naga` is also available when `wgpu_core` is enabled.
*/

use crate::Adapter;
