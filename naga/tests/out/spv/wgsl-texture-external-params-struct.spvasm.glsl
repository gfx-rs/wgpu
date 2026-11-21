#version 460
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _4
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
    _4 _m2;
    _4 _m3;
    mat3x2 _m4;
    mat3x2 _m5;
    uvec2 _m6;
    uint _m7;
};

struct _16
{
    mat4 _m0;
    mat3 _m1;
    _4 _m2;
    _4 _m3;
    vec2 _m4;
    vec2 _m5;
    vec2 _m6;
    vec2 _m7;
    vec2 _m8;
    vec2 _m9;
    uvec2 _m10;
    uint _m11;
};

struct _17
{
    mat4 _m0;
    mat3 _m1;
    _4 _m2;
    _4 _m3;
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

_13 _32 = _13(mat4(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0)), mat3(vec3(0.0), vec3(0.0), vec3(0.0)), _4(0.0, 0.0, 0.0, 0.0), _4(0.0, 0.0, 0.0, 0.0), mat3x2(vec2(0.0), vec2(0.0), vec2(0.0)), mat3x2(vec2(0.0), vec2(0.0), vec2(0.0)), uvec2(0u), 0u);

_13 _82(_17 _83)
{
    return _13(_83._m0, _83._m1, _83._m2, _83._m3, mat3x2(_83._m4, _83._m5, _83._m6), mat3x2(_83._m7, _83._m8, _83._m9), _83._m10, _83._m11);
}

_13 _49()
{
    _13 _59 = _13(mat4(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0)), mat3(vec3(0.0), vec3(0.0), vec3(0.0)), _4(0.0, 0.0, 0.0, 0.0), _4(0.0, 0.0, 0.0, 0.0), mat3x2(vec2(0.0), vec2(0.0), vec2(0.0)), mat3x2(vec2(0.0), vec2(0.0), vec2(0.0)), uvec2(0u), 0u);
    _59 = _13(_26._m0._m0, _26._m0._m1, _26._m0._m2, _26._m0._m3, mat3x2(_26._m0._m4, _26._m0._m5, _26._m0._m6), mat3x2(_26._m0._m7, _26._m0._m8, _26._m0._m9), _26._m0._m10, _26._m0._m11);
    _59._m4 = mat3x2(vec2(1.0, 0.0), vec2(0.0, 1.0), vec2(0.0));
    return _59;
}

uvec2 _43(texture2D _36, texture2D _38, texture2D _40, _13 _42)
{
    return uvec2(textureSize(_36, int(0u)));
}

void main()
{
    _32 = _49();
    _29._m0[0u] = _32._m4[1u].y;
    _29._m0[1u] = _26._m0._m9.x;
    _29._m0[2u] = float(_43(_18, _21, _22, _82(_23._m0)).x);
}

