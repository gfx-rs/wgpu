#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _5
{
    vec4 _m0;
};

struct _7
{
    vec2 _m0;
};

layout(set = 0, binding = 0, std430) readonly buffer _12_11
{
    uint _m0[];
} _11;

layout(set = 0, binding = 1, std430) buffer _15_14
{
    float _m0[];
} _14;

layout(push_constant, std430) uniform _29_31
{
    uint _m0[6];
} _31;

void main()
{
    _14._m0[0u] = float(((_31._m0[4u] - 0u) / 4u) + ((_31._m0[5u] - 0u) / 4u));
}

