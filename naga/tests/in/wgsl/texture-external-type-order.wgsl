// Types that follow the external texture in the type arena.
@group(0) @binding(0)
var tex: texture_external;

struct Data {
  value: vec4<f32>,
  flag: u32,
}

@group(0) @binding(4)
var<uniform> data: Data;

@group(0) @binding(5)
var<storage, read_write> out: array<f32, 4>;

fn dimensions(t: texture_external) -> vec2<u32> {
  return textureDimensions(t);
}

@compute @workgroup_size(1)
fn main() {
  out[0] = data.value.x + f32(data.flag) + f32(dimensions(tex).x);
}
