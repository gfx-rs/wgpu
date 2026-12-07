#version 460
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _4
{
    uint _m0;
};

layout(set = 0, binding = 0, std430) buffer _7_6
{
    _4 _m0;
} _6;

uint _9 = 0u;
uint _12 = 0u;

void main()
{
    uvec4 _27 = uvec4(0u);
    uint _30 = 0u;
    uint _33 = 0u;
    _9 = gl_SubgroupInvocationID;
    _12 = gl_SubgroupSize;
    _27 = uvec4(0u);
    _30 = 0u;
    _33 = 0u;
    _27 = uvec4(_9, _12, 3u, 4u);
    _30 = subgroupBallotFindLSB(_27);
    _33 = subgroupBallotFindMSB(_27);
    _6._m0._m0 = _30 + _33;
}

