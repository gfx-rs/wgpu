enable f16;
enable wgpu_int64;

struct Inner {
    a: f16,
    b: vec3<f16>,
}

struct Immediates {
    scalar: f16,
    float: f32,
    int: i32,
    uint: u32,
    long: u64,
    inner: Inner,
    m: mat2x3<f16>,
}

var<immediate> im: Immediates;

@compute @workgroup_size(1)
fn members(@builtin(local_invocation_index) idx: u32) {
    var all = im;
    var nested_component = im.inner.b.z;
    var column = im.m[1];
    var dynamic_column = im.m[idx];
    var dynamic_component = im.m[idx][idx];
}

// This has no `f16` values, so it uses its regular type.
var<immediate> regular: vec4<f32>;
var<immediate> single: f16;

@fragment
fn regular_type() -> @location(0) vec4<f32> {
    return regular;
}

@fragment
fn bare_scalar() -> @location(0) vec4<f32> {
    return vec4(f32(single));
}
