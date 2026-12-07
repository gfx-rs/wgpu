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

struct type_1 {
    uint member;
};
uint global = 0u;

layout(std430) buffer type_1_block_0Compute { type_1 _group_0_binding_0_cs; };


void main() {
    uint param = gl_SubgroupInvocationID;
    global = param;
    uint _e5 = global;
    uvec4 _e7 = subgroupBallot((_e5 != 0u));
    uint _e8 = subgroupBallotFindLSB(_e7);
    uint _e9 = subgroupBallotFindMSB(_e7);
    _group_0_binding_0_cs.member = (_e8 + _e9);
}

