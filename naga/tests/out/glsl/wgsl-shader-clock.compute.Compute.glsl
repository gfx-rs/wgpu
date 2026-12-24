#version 450 core
#extension GL_ARB_compute_shader : require
#extension GL_ARB_shader_storage_buffer_object : require
#extension GL_ARB_shader_clock : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(std430) buffer type_1_block_0Compute { uint _group_0_binding_0_cs[]; };


uint elapsed(uvec2 start, uvec2 end) {
    return (end.x - start.x);
}

void main() {
    uvec2 _e0 = clock2x32ARB();
    uint _e5 = _group_0_binding_0_cs[1];
    _group_0_binding_0_cs[0] = (_e5 * 3u);
    uvec2 _e8 = clock2x32ARB();
    uint _e11 = elapsed(_e0, _e8);
    _group_0_binding_0_cs[2] = _e11;
    return;
}

