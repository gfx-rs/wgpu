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


void main() {
    uint param = gl_NumSubgroups;
    uint param_1 = gl_SubgroupID;
    uint param_2 = gl_SubgroupSize;
    uint param_3 = gl_SubgroupInvocationID;
    global = param;
    global_1 = param_1;
    global_2 = param_2;
    global_3 = param_3;
    uint _e14 = global_2;
    uint _e15 = global_3;
    barrier();
    uvec4 _e18 = subgroupBallot(((_e15 & 1u) == 1u));
    uvec4 _e19 = subgroupBallot(true);
    bool _e21 = subgroupAll((_e15 != 0u));
    bool _e23 = subgroupAny((_e15 == 0u));
    uint _e24 = subgroupAdd(_e15);
    uint _e25 = subgroupMul(_e15);
    uint _e26 = subgroupMin(_e15);
    uint _e27 = subgroupMax(_e15);
    uint _e28 = subgroupAnd(_e15);
    uint _e29 = subgroupOr(_e15);
    uint _e30 = subgroupXor(_e15);
    uint _e31 = subgroupExclusiveAdd(_e15);
    uint _e32 = subgroupExclusiveMul(_e15);
    uint _e33 = subgroupInclusiveAdd(_e15);
    uint _e34 = subgroupInclusiveMul(_e15);
    uint _e35 = subgroupBroadcastFirst(_e15);
    uint _e36 = subgroupBroadcast(_e15, 4u);
    uint _e39 = subgroupShuffle(_e15, ((_e14 - 1u) - _e15));
    uint _e40 = subgroupShuffleDown(_e15, 1u);
    uint _e41 = subgroupShuffleUp(_e15, 1u);
    uint _e43 = subgroupShuffleXor(_e15, (_e14 - 1u));
}

