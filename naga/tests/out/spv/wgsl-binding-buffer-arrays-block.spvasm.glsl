#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer _4_11
{
    uint _m0;
    uint _m1;
} _11[2];

layout(set = 0, binding = 1, std430) buffer _4_13
{
    uint _m0;
    uint _m1;
} _13[2];

layout(set = 0, binding = 2, std140) uniform _6_14
{
    uvec4 _m0;
} _14[2];

uint _16(uint _18, uint _19)
{
    return _18 % ((_19 == 0u) ? 1u : _19);
}

void main()
{
    uint _35 = _16(gl_WorkGroupID.x, 2u);
    _13[_35] = _4(_11[_35]._m0 * _14[_35]._m0.x, _11[_35]._m1 * _14[1u]._m0.y);
}

