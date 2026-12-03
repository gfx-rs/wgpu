#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _9
{
    vec3 _m0;
    float _m1;
};

struct _24
{
    vec2 _m0;
    vec2 _m1;
    vec2 _m2;
};

struct _25
{
    vec2 _m0;
    vec2 _m1;
    vec2 _m2;
    vec2 _m3;
};

layout(set = 0, binding = 1, std430) buffer _34_33
{
    _9 _m0;
} _33;

layout(set = 0, binding = 2, std430) readonly buffer _37_36
{
    vec2 _m0[];
} _36;

layout(set = 0, binding = 3, std140) uniform _40_39
{
    vec4 _m0[20];
} _39;

layout(set = 0, binding = 4, std140) uniform _43_42
{
    vec3 _m0;
} _42;

layout(set = 0, binding = 5, std140) uniform _46_45
{
    _24 _m0;
} _45;

layout(set = 0, binding = 6, std140) uniform _49_48
{
    mat2x4 _m0[2][2];
} _48;

layout(set = 0, binding = 7, std140) uniform _52_51
{
    _25 _m0[2][2];
} _51;

shared float _29[10];
shared uint _31;

void _56(vec3 _55)
{
}

void _60()
{
    int _71 = 1;
    _33._m0._m0 = vec3(1.0);
    _33._m0._m0.x = 1.0;
    _33._m0._m0.x = 2.0;
    _33._m0._m0[_71] = 3.0;
    _56(_33._m0._m0);
}

void main()
{
    float _118 = 1.0;
    bool _120 = true;
    uint _122 = 0u;
    _122 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (_122 >= 10u)
        {
            break;
        }
        _29[_122] = 0.0;
        _122++;
        continue;
    }
    if (gl_LocalInvocationIndex == 0u)
    {
        _31 = 0u;
    }
    barrier();
    _60();
    _29[7u] = (mat4x2(_51._m0[0u][0u]._m0, _51._m0[0u][0u]._m1, _51._m0[0u][0u]._m2, _51._m0[0u][0u]._m3) * _48._m0[0u][0u][0u]).x;
    _29[6u] = (mat3x2(_45._m0._m0, _45._m0._m1, _45._m0._m2) * _42._m0).x;
    _29[5u] = _36._m0[1u].y;
    _29[4u] = _39._m0[0u].w;
    _29[3u] = _33._m0._m1;
    _29[2u] = _33._m0._m0.x;
    _33._m0._m1 = 4.0;
    _29[1u] = float(uint(_36._m0.length()));
    atomicExchange(_31, 2u);
}

