#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;


void main() {
    int local = 0;
    uint local_1 = 0u;
    float local_2 = 0.0;
    float local_3 = 0.0;
    vec2 local_4 = vec2(0.0);
    float local_5[4] = float[4](0.0, 0.0, 0.0, 0.0);
    float local_6 = 0.0;
    vec2 local_7 = vec2(0.0);
    local = 1;
    local_1 = 1u;
    local_2 = 1.0;
    local_3 = 1.0;
    local_4 = vec2(1.0);
    local_5 = float[4](1.0, 1.0, 1.0, 1.0);
    local_6 = 1.0;
    local_7 = vec2(1.0);
    return;
}

