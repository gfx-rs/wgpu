// These are identical to the external texture params types, so they share
// their handles.
struct NagaExternalTextureTransferFn {
  a: f32,
  b: f32,
  g: f32,
  k: f32,
}

struct NagaExternalTextureParams {
  yuv_conversion_matrix: mat4x4<f32>,
  gamut_conversion_matrix: mat3x3<f32>,
  src_tf: NagaExternalTextureTransferFn,
  dst_tf: NagaExternalTextureTransferFn,
  sample_transform: mat3x2<f32>,
  load_transform: mat3x2<f32>,
  size: vec2<u32>,
  num_planes: u32,
}

@group(0) @binding(0)
var tex: texture_external;

@group(0) @binding(4)
var<uniform> u: NagaExternalTextureParams;

@group(0) @binding(5)
var<storage, read_write> out: array<f32, 4>;

var<private> p: NagaExternalTextureParams;

fn dimensions(t: texture_external) -> vec2<u32> {
  return textureDimensions(t);
}

fn make_params() -> NagaExternalTextureParams {
  var ret = u;
  ret.sample_transform = mat3x2<f32>(1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
  return ret;
}

@compute @workgroup_size(1)
fn main() {
  p = make_params();
  out[0] = p.sample_transform[1].y;
  out[1] = u.load_transform[2].x;
  out[2] = f32(dimensions(tex).x);
}
