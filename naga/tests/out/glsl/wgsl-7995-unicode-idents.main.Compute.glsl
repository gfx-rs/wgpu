#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(std430) readonly buffer type_block_0Compute { float _group_0_binding_0_cs; };


void main() {
    float local = 0.0;
    float _e1 = _group_0_binding_0_cs;
    local = (_e1 + 9001.0);
    return;
}

