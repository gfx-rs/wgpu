+++
category = "bug-fixes"
area = "webgpu"
+++

Fixed `wgpu` failing to compile on Wasm when `fragile-send-sync-non-atomic-wasm` is enabled without the `std` feature.
