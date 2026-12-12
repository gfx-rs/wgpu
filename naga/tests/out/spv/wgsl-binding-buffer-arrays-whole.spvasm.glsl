#version 460
#extension GL_EXT_nonuniform_qualifier : require

struct _9
{
    uint _m0;
};

layout(set = 0, binding = 0, std430) readonly buffer _4_11
{
    float _m0;
    float _m1;
} _11[4];

layout(set = 0, binding = 1, std430) buffer _5_15
{
    float _m0;
    float _m1;
} _15[4];

layout(location = 0) flat in uint _23;
layout(location = 0) out vec4 _26;
_4 _18 = _4(0.0, 0.0);

void main()
{
    uint _33 = _9(_23)._m0;
    _18 = _11[nonuniformEXT(_33)];
    _4 _39 = _11[0u];
    _5 _43 = _15[2u];
    _15[nonuniformEXT(_33)] = _5(_39._m0, _39._m1);
    _15[1u] = _43;
    _26 = vec4(_18._m0, _18._m1, _39._m0 + _43._m0, _39._m1 + _43._m1);
}

