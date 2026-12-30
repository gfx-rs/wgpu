// The uniform matrix layout pass adds types after the external texture.
@group(0) @binding(0)
var tex: texture_external;

@group(0) @binding(4)
var<uniform> m: mat3x2<f32>;

@group(0) @binding(5)
var<storage, read_write> out: array<f32, 4>;

fn dimensions(t: texture_external) -> vec2<u32> {
  return textureDimensions(t);
}

@compute @workgroup_size(1)
fn main() {
  out[0] = m[1].y;
  out[1] = f32(dimensions(tex).x);
}
