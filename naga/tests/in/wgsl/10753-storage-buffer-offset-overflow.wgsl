struct S {
  a: u32,
  b: u32,
  c: u32,
}

@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> structs: array<S>;

@compute @workgroup_size(1)
fn main() {
  // 1073741824 * 4 (u32 stride) overflows a 32-bit byte offset; ensure HLSL
  // emits an aligned out-of-bounds address instead of panicking or wrapping.
  buf[1073741824] = buf[0];
  buf[0] = buf[1073741824];

  // 357913941 * 12 = 4294967292 fits in u32, but adding member c's offset (8)
  // overflows a 32-bit byte offset.
  structs[357913941].c = 1u;
  buf[0] = structs[357913941].c;
}
