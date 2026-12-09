#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _9
{
    vec3 _m0;
    float _m1;
};

struct _26
{
    vec2 _m0;
    vec2 _m1;
    vec2 _m2;
};

struct _27
{
    vec2 _m0;
    vec2 _m1;
    vec2 _m2;
    vec2 _m3;
};

layout(set = 0, binding = 1, std430) buffer _37_36
{
    _9 _m0;
} _36;

layout(set = 0, binding = 2, std430) readonly buffer _40_39
{
    vec2 _m0[];
} _39;

layout(set = 0, binding = 3, std140) uniform _43_42
{
    vec4 _m0[20];
} _42;

layout(set = 0, binding = 4, std140) uniform _46_45
{
    vec3 _m0;
} _45;

layout(set = 0, binding = 5, std140) uniform _49_48
{
    _26 _m0;
} _48;

layout(set = 0, binding = 6, std140) uniform _52_51
{
    mat2x4 _m0[2][2];
} _51;

layout(set = 0, binding = 7, std140) uniform _55_54
{
    _27 _m0[2][2];
} _54;

shared float _31[10];
shared uint _34;

void _59(vec3 _58)
{
}

void _63()
{
    int _74 = 1;
    _36._m0._m0 = vec3(1.0);
    _36._m0._m0.x = 1.0;
    _36._m0._m0.x = 2.0;
    _36._m0._m0[_74] = 3.0;
    _59(_36._m0._m0);
}

mat4x2 _100(_27 _102)
{
    return mat4x2(_102._m0, _102._m1, _102._m2, _102._m3);
}

mat3x2 _109(_26 _111)
{
    return mat3x2(_111._m0, _111._m1, _111._m2);
}

void main()
{
    float _135 = 1.0;
    bool _137 = true;
    if (gl_LocalInvocationIndex == 0u)
    {
        _31 = float[](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        _34 = 0u;
    }
    barrier();
    _63();
    _31[7u] = (_100(_54._m0[0u][0u]) * _51._m0[0u][0u][0u]).x;
    _31[6u] = (_109(_48._m0) * _45._m0).x;
    _31[5u] = _39._m0[1u].y;
    _31[4u] = _42._m0[0u].w;
    _31[3u] = _36._m0._m1;
    _31[2u] = _36._m0._m0.x;
    _36._m0._m1 = 4.0;
    _31[1u] = float(uint(_39._m0.length()));
    atomicExchange(_34, 2u);
}

