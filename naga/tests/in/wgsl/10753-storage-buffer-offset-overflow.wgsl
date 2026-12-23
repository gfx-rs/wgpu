@group(0) @binding(0) var<storage, read_write> buf: array<u32>;

@compute @workgroup_size(1)
fn main() {
  // 1073741824 * 4 (u32 stride) overflows a 32-bit byte offset; ensure HLSL
  // emits an out-of-bounds address instead of panicking or wrapping to 0.
  buf[1073741824] = buf[0];
  buf[0] = buf[1073741824];
}
