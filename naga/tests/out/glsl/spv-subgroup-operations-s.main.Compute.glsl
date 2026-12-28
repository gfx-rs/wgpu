#version 430 core
#extension GL_ARB_compute_shader : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_shuffle_relative : require
#extension GL_KHR_shader_subgroup_quad : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

uint global = 0u;

uint global_1 = 0u;

uint global_2 = 0u;

uint global_3 = 0u;


void function() {
    uint _e6 = global_2;
    uint _e7 = global_3;
    barrier();
    uvec4 _e10 = subgroupBallot(((_e7 & 1u) == 1u));
    uvec4 _e11 = subgroupBallot(true);
    bool _e13 = subgroupAll((_e7 != 0u));
    bool _e15 = subgroupAny((_e7 == 0u));
    uint _e16 = subgroupAdd(_e7);
    uint _e17 = subgroupMul(_e7);
    uint _e18 = subgroupMin(_e7);
    uint _e19 = subgroupMax(_e7);
    uint _e20 = subgroupAnd(_e7);
    uint _e21 = subgroupOr(_e7);
    uint _e22 = subgroupXor(_e7);
    uint _e23 = subgroupExclusiveAdd(_e7);
    uint _e24 = subgroupExclusiveMul(_e7);
    uint _e25 = subgroupInclusiveAdd(_e7);
    uint _e26 = subgroupInclusiveMul(_e7);
    uint _e27 = subgroupBroadcastFirst(_e7);
    uint _e28 = subgroupBroadcast(_e7, 4u);
    uint _e31 = subgroupShuffle(_e7, ((_e6 - 1u) - _e7));
    uint _e32 = subgroupShuffleDown(_e7, 1u);
    uint _e33 = subgroupShuffleUp(_e7, 1u);
    uint _e35 = subgroupShuffleXor(_e7, (_e6 - 1u));
    return;
}

void main() {
    uint param = gl_NumSubgroups;
    uint param_1 = gl_SubgroupID;
    uint param_2 = gl_SubgroupSize;
    uint param_3 = gl_SubgroupInvocationID;
    global = param;
    global_1 = param_1;
    global_2 = param_2;
    global_3 = param_3;
    function();
}

