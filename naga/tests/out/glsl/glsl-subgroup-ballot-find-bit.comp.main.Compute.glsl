#version 430 core
#extension GL_ARB_compute_shader : require
#extension GL_ARB_shader_storage_buffer_object : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_shuffle_relative : require
#extension GL_KHR_shader_subgroup_quad : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct Output {
    uint result;
};
layout(std430) buffer Output_block_0Compute { Output _group_0_binding_0_cs; };

uint gen_gl_SubgroupInvocationID_1 = 0u;

uint gen_gl_SubgroupSize_1 = 0u;


void main() {
    uint gen_gl_SubgroupInvocationID = gl_SubgroupInvocationID;
    uint gen_gl_SubgroupSize = gl_SubgroupSize;
    uvec4 mask = uvec4(0u);
    uint lsb = 0u;
    uint msb = 0u;
    gen_gl_SubgroupInvocationID_1 = gen_gl_SubgroupInvocationID;
    gen_gl_SubgroupSize_1 = gen_gl_SubgroupSize;
    mask = uvec4(0u);
    lsb = 0u;
    msb = 0u;
    uint _e8 = gen_gl_SubgroupInvocationID_1;
    uint _e9 = gen_gl_SubgroupSize_1;
    mask = uvec4(_e8, _e9, 3u, 4u);
    uvec4 _e14 = mask;
    uint _e15 = subgroupBallotFindLSB(_e14);
    lsb = _e15;
    uvec4 _e17 = mask;
    uint _e18 = subgroupBallotFindMSB(_e17);
    msb = _e18;
    uint _e20 = lsb;
    uint _e21 = msb;
    _group_0_binding_0_cs.result = (_e20 + _e21);
    return;
}

