#version 450

struct S {
    float a;
    float b[4];
};

void f(inout float x) {
    x += 1.0;
}

void g(out float x) {
    x = 2.0;
}

void h(inout vec2 v) {
    v += vec2(1.0);
}

void main() {
    S s;
    s.a = 0.0;
    s.b[2] = 0.0;
    f(s.a);
    f(s.b[2]);
    g(s.a);
    int i = 1;
    f(s.b[i]);
    vec4 v = vec4(0.0);
    f(v.x);
    mat2 m = mat2(1.0);
    h(m[0]);
}
