#version 460
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _12
{
    float _m0;
    float _m1;
    float _m2;
    float _m3;
};

struct _13
{
    mat4 _m0;
    mat3 _m1;
    _12 _m2;
    _12 _m3;
    mat3x2 _m4;
    mat3x2 _m5;
    uvec2 _m6;
    uint _m7;
};

struct _16
{
    vec2 _m0;
    vec2 _m1;
    vec2 _m2;
};

struct _17
{
    mat4 _m0;
    mat3 _m1;
    _12 _m2;
    _12 _m3;
    vec2 _m4;
    vec2 _m5;
    vec2 _m6;
    vec2 _m7;
    vec2 _m8;
    vec2 _m9;
    uvec2 _m10;
    uint _m11;
};

layout(set = 0, binding = 3, std140) uniform _24_23
{
    _17 _m0;
} _23;

layout(set = 0, binding = 4, std140) uniform _27_26
{
    _16 _m0;
} _26;

layout(set = 0, binding = 5, std430) buffer _30_29
{
    float _m0[4];
} _29;

layout(set = 0, binding = 0) uniform texture2D _18;
layout(set = 0, binding = 1) uniform texture2D _21;
layout(set = 0, binding = 2) uniform texture2D _22;

_13 _45(_17 _46)
{
    return _13(_46._m0, _46._m1, _46._m2, _46._m3, mat3x2(_46._m4, _46._m5, _46._m6), mat3x2(_46._m7, _46._m8, _46._m9), _46._m10, _46._m11);
}

uvec2 _40(texture2D _33, texture2D _35, texture2D _37, _13 _39)
{
    return uvec2(textureSize(_33, int(0u)));
}

void main()
{
    _29._m0[0u] = _26._m0._m1.y;
    _29._m0[1u] = float(_40(_18, _21, _22, _45(_23._m0)).x);
}

