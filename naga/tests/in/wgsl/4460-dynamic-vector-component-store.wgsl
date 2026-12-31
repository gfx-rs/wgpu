struct S {
    v: vec3<f32>,
}

var<private> p: vec4<u32>;
var<workgroup> w: vec4<u32>;

@group(0) @binding(0)
var<storage, read_write> out: vec4<f32>;

fn store_component(v: ptr<function, vec4<bool>>, i: i32) {
    (*v)[i] = true;
}

@compute @workgroup_size(1)
fn main(@builtin(workgroup_id) id: vec3<u32>) {
    let i = id.x;

    var v: vec4<f32>;
    v[i] = 1.0;
    v[i] += 2.0;
    for (var j = i; j < id.y; j++) {
        v[j] = f32(j);
    }

    var s: S;
    s.v[i] = v[i];

    var a: array<vec2<i32>, 2>;
    a[id.y][i] = 3;

    var m: mat4x4<f32>;
    m[1][i] = 4.0;

    var b: vec4<bool>;
    store_component(&b, i32(i));

    p[i] = 5u;

    // These are left as they are.
    v[2] = 6.0;
    w[i] = 7u;
    out[i] = v[i] + s.v[i] + m[1][i] + f32(a[id.y][i]) + f32(b[i]) + f32(p[i]) + f32(w[i]);
}
