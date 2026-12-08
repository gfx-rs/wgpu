#version 460
#extension GL_EXT_nonuniform_qualifier : require

struct _7
{
    uint _m0;
};

layout(set = 0, binding = 0, std430) readonly buffer _4_9
{
    float _m0;
    float _m1;
} _9[4];

layout(set = 0, binding = 1, std430) buffer _4_13
{
    float _m0;
    float _m1;
} _13[4];

layout(location = 0) flat in uint _19;
layout(location = 0) out vec4 _22;
_4 _14 = _4(0.0, 0.0);

void main()
{
    uint _28 = _7(_19)._m0;
    _14 = _9[nonuniformEXT(_28)];
    _4 _34 = _9[0u];
    _13[nonuniformEXT(_28)] = _34;
    _13[1u] = _14;
    _22 = vec4(_14._m0, _14._m1, _34._m0, _34._m1);
}

