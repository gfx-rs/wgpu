# Metal 4 execution prototype for review

This is a source reference extracted from maple-quartz18/sunrise commit
072639d665f3ddb56753b57f0a2ecfd940291d54, not a compiled wgpu backend module.
It follows #11496 to show the intended execution capability beyond device discovery.

`wgpu-30-hal-interop.patch` contains the actual HAL changes against the vendored
wgpu-hal tree at Sunrise baseline 074eb1d37aa. Strip two path components to apply
it to a matching upstream layout. It does not apply cleanly to current upstream;
this draft requests architectural review while the API port remains unfinished.

The original implementation uses vendored wgpu 30.0.1 and Metal-Rust revision
897b5b3e3244a091653e4f9b4759c08fd0ccf77a. These files require the original
HAL interoperability extensions and are deliberately not wired into this workspace.
They do not establish compatibility with this branch's wgpu version.

- metal4_culling.rs imports wgpu buffers and compute pipelines, creates Metal 4
  argument tables and a residency set, encodes compute stages with fences, and submits them.
- metal4_terrain.rs imports render attachments and bindings, generates indirect
  commands on the GPU, and executes terrain draws with Metal 4 render encoders.
- native_pending.rs retains submitted work, allocators, residency and resource
  owners until completion, and gates subsequent wgpu submissions using Shared Events.
- renderer_handoff.rs shows the application's integration points.

The original consumer event implementation is in Sunrise's
crates/sunrise-metalfx/src/interpolation.rs (ConsumerWait). Required HAL changes
include native resource and pipeline imports, binding reflection, exact submission
fences, strict event synchronization and atomic submit preparation.

## Validation and limits

On the original Sunrise checkout: four Metal cross-queue tests and one renderer
culling/scalar comparison passed; sunrise-metalfx Clippy and sunrise-official build
passed. These are original-checkout results, not tests of this upstream branch.
The asynchronous version has been installed and launched; real-scene performance
recovery has not been verified. Queue/resource creation per call remains an
optimization target. This is not a claim that every WebGPU operation uses Metal 4.

## Proposed next integration slice

Agree on the minimal HAL interop and synchronization contract, port it to the
current upstream API, add an executable compute round-trip test that blocks the
producer with an event and proves scheduling returns before GPU completion, then
move reusable execution/resource state into a persistent backend context.

The existing wgpu licenses apply to this extracted source.
