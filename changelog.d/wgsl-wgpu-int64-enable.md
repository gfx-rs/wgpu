+++
category = "major"
+++

#### `i64` and `u64` are now behind a WGSL `enable` extension

WGSL shaders using `i64`, `u64` or the `li`/`lu` literal suffixes must now request them with `enable wgpu_int64;`. `Features::SHADER_INT64` is still required.

```wgsl
// WGSL shaders must now include this directive:
enable wgpu_int64;
```
