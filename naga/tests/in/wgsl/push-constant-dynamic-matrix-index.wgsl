// The Vulkan environment spec (`VUID-RuntimeSpirv-None-04745`) requires that
// all indices into a `PushConstant` variable are dynamically uniform. So naga
// must load the whole matrix, and then apply the dynamic index to the loaded
// value.
//
// Naming (mirrors `mat_cx2.wgsl`):
// C = constant index, V = variable (dynamic) index, first into the matrix and
// then into the column.

struct Inner {
    m: mat2x3<f32>,
}

struct Immediates {
    m: mat4x4<f32>,
    inner: Inner,
    m2: mat3x2<f32>,
}

var<immediate> im: Immediates;

@group(0) @binding(0)
var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(4)
fn main(@builtin(local_invocation_index) idx: u32) {
    let m_c = im.m[1];
    let m_v = im.m[idx];
    let m_cv = im.m[1][idx];
    let m_vc = im.m[idx][2];
    let m_vv = im.m[idx][idx];

    let signed_idx = i32(idx);
    let inner_v = im.inner.m[signed_idx];
    let m2_v = im.m2[idx];

    out[0] = m_c + m_v;
    out[1] = vec4(m_cv, m_vc, m_vv, 0.0);
    out[2] = vec4(inner_v, 0.0);
    out[3] = vec4(m2_v, 0.0, 0.0);
}

var<immediate> bare: mat3x3<f32>;

@fragment
fn bare_matrix(@location(0) @interpolate(flat, either) idx: u32) -> @location(0) vec4<f32> {
    let p = &bare[idx];
    return vec4((*p).xy, bare[idx][idx], 1.0);
}
