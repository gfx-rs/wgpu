+++
category = "changes"
area = "gles"
+++

On Android, `wgpu-hal`'s GLES backend now resolves `ANativeWindow_setBuffersGeometry` lazily from `libandroid.so` via `libloading` instead of hard-linking `ndk-sys`/`libandroid.so`. Offscreen and headless Android binaries with the `gles` feature enabled no longer record a `DT_NEEDED` dependency on `libandroid.so`, and surface creation returns a descriptive `InstanceError` if `libandroid.so` is unavailable.
