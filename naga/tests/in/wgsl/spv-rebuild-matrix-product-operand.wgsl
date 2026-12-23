struct Matrices {
    a: mat2x3f,
    b: mat3x2f,
    c: mat3x3f,
    d: mat4x3f,
    v: vec3f,
}

@group(0) @binding(0) var<storage, read_write> m: Matrices;

@compute @workgroup_size(1)
fn main() {
    // Not rebuilt: both operands are square, or one is not a matrix.
    m.c = m.c * m.c;
    m.v = m.d * vec4f(m.v, 1.0);
    m.a = m.a * 2.0;

    // The left operand is rebuilt.
    m.c = m.a * m.b;
    m.a = m.c * m.a;
    m.b = m.b * m.c;
    m.d = m.c * m.d;
    m.c = transpose(m.b) * transpose(m.a);
}
