/*!
# Shader clocks

`wgpu` supports reading a clock from within a shader, which can be used to measure how long parts of a shader take to execute.
This is a native-only extension and is not part of core WebGPU.

## Requirements

- Request [`Features::SHADER_SUBGROUP_CLOCK`] when creating the device.
- Add `enable wgpu_shader_clock;` to each WGSL module that reads a clock.

## WGSL Syntax

```wgsl
fn readSubgroupClock() -> vec2<u32>
```

This can be used in any shader stage. It returns a 64-bit tick count, with the low 32 bits in `x` and the high 32 bits in `y`. The count wraps on overflow.

Values can only be compared to others read within the same subgroup.

The duration of a tick is unspecified and need not be constant, so only use the values relative to each other. In particular, they are not comparable to the values written by timestamp queries.

```wgsl
enable wgpu_shader_clock;
enable wgpu_int64; // Only needed for `elapsed_u64`.

@group(0) @binding(0)
var<storage, read_write> ticks: array<vec2<u32>>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let start = readSubgroupClock();
    // ... work to measure ...
    let end = readSubgroupClock();

    ticks[id.x] = elapsed(start, end);
}

// Works without 64-bit integer support.
fn elapsed(start: vec2<u32>, end: vec2<u32>) -> vec2<u32> {
    let low = end.x - start.x;
    // Borrow from the high half if the low half wrapped.
    let high = end.y - start.y - u32(end.x < start.x);
    return vec2(low, high);
}

// Simpler, but requires `Features::SHADER_INT64`.
fn elapsed_u64(start: vec2<u32>, end: vec2<u32>) -> u64 {
    let start_ticks = (u64(start.y) << 32) | u64(start.x);
    let end_ticks = (u64(end.y) << 32) | u64(end.x);
    return end_ticks - start_ticks;
}
```

## Backend Notes

- Vulkan uses `OpReadClockKHR` from `SPV_KHR_shader_clock`.
- GLES uses `clock2x32ARB` from `GL_ARB_shader_clock`, or `clock2x32EXT` from `GL_EXT_shader_clock`.
- Not supported on DX12 or Metal, since HLSL and MSL have no built-in way to read a clock.

## References

- [`VK_KHR_shader_clock`](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_shader_clock.html)
- [`SPV_KHR_shader_clock`](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_shader_clock.html)
- [`GL_ARB_shader_clock`](https://registry.khronos.org/OpenGL/extensions/ARB/ARB_shader_clock.txt)
- [`GL_EXT_shader_clock`](https://github.com/KhronosGroup/GLSL/blob/main/extensions/ext/GL_EXT_shader_clock.txt)
*/

use crate::Features;
