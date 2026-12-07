#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(std140) uniform type_block_0Compute { float _group_0_binding_0_cs; };


void main() {
    uvec3 id = gl_GlobalInvocationID;
    int local = 0;
    int local_1 = 0;
    float phony = _group_0_binding_0_cs;
    float phony_1 = _group_0_binding_0_cs;
    local = 5;
    int phony_2 = local;
    local_1 = 5;
    int b = local_1;
    float phony_3 = _group_0_binding_0_cs;
    return;
}

