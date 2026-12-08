#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct S {
    float a;
    mat3x2 m;
};
layout(std430) buffer type_3_block_0Compute { float _group_0_binding_0_cs[4]; };


void main() {
    S s = S(0.0, mat3x2(0.0));
    float local = 0.0;
    s.m = mat3x2(vec2(1.0, 2.0), vec2(3.0, 4.0), vec2(5.0, 6.0));
    s.m[1] = vec2(5.0, 6.0);
    float _e22 = s.m[1][1];
    _group_0_binding_0_cs[0] = _e22;
    float _e28 = s.m[2][1];
    local = _e28;
    float _e30 = local;
    _group_0_binding_0_cs[1] = _e30;
    return;
}

