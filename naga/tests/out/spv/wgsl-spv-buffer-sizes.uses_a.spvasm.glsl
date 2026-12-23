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

layout(set = 0, binding = 0, std430) readonly buffer _17_16
{
    uint _m0[];
} _16;

layout(set = 0, binding = 1, std430) buffer _20_19
{
    float _m0[];
} _19;

layout(push_constant, std430) uniform _12_11
{
    _5 _m0;
    uint _m1[2];
} _11;

void main()
{
    _19._m0[0u] = _11._m0._m0.x * float((_11._m1[0u] - 0u) / 4u);
}

