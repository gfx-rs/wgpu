@group(0) @binding(0) var<uniform> view: mat4x4f;

// Uses its matrix parameters itself: no copies.
fn inner(m: mat4x4f, normal: mat3x3f, p: vec3f) -> vec4f {
    return m * vec4f(normal * p, 1.0);
}

// Passes its matrix parameters on, in a loop: one copy of each, on entry. Its
// own use of `m` and the vector it passes on stay the parameters.
fn outer(m: mat4x4f, normal: mat3x3f, p: vec3f) -> vec4f {
    var sum = m[1];
    for (var i = 0; i < 4; i++) {
        sum += inner(m, normal, p * f32(i));
    }
    return sum;
}

// Passes on values computed from its matrix parameter: no copy.
fn transformed(m: mat4x4f, p: vec3f) -> vec4f {
    return inner(transpose(m), mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz), p);
}

@fragment
fn main(@location(0) p: vec3f) -> @location(0) vec4f {
    return outer(view, mat3x3f(view[0].xyz, view[1].xyz, view[2].xyz), p) + transformed(view, p);
}
