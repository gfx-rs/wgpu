#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _9
{
    vec3 _m0;
    float _m1;
};

struct _22
{
    vec2 _m0;
    vec2 _m1;
    vec2 _m2;
};

struct _23
{
    vec2 _m0;
    vec2 _m1;
    vec2 _m2;
    vec2 _m3;
};

layout(set = 0, binding = 1, std430) buffer _32_31
{
    _9 _m0;
} _31;

layout(set = 0, binding = 2, std430) readonly buffer _35_34
{
    vec2 _m0[];
} _34;

layout(set = 0, binding = 3, std140) uniform _38_37
{
    vec4 _m0[20];
} _37;

layout(set = 0, binding = 4, std140) uniform _41_40
{
    vec3 _m0;
} _40;

layout(set = 0, binding = 5, std140) uniform _44_43
{
    _22 _m0;
} _43;

layout(set = 0, binding = 6, std140) uniform _47_46
{
    mat2x4 _m0[2][2];
} _46;

layout(set = 0, binding = 7, std140) uniform _50_49
{
    _23 _m0[2][2];
} _49;

shared float _27[10];
shared uint _29;

void main()
{
    uint _92 = 0u;
    bool _84 = true;
    vec3 _89 = vec3(0.0);
    float _82 = 1.0;
    int _86 = 0;
    _92 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (_92 >= 10u)
        {
            break;
        }
        _27[_92] = 0.0;
        _92++;
        continue;
    }
    if (gl_LocalInvocationIndex == 0u)
    {
        _29 = 0u;
    }
    barrier();
    _86 = 1;
    _89 = vec3(0.0);
    _31._m0._m0 = vec3(1.0);
    _31._m0._m0.x = 1.0;
    _31._m0._m0.x = 2.0;
    _31._m0._m0[_86] = 3.0;
    _89 = _31._m0._m0;
    _27[7u] = (mat4x2(_49._m0[0u][0u]._m0, _49._m0[0u][0u]._m1, _49._m0[0u][0u]._m2, _49._m0[0u][0u]._m3) * _46._m0[0u][0u][0u]).x;
    _27[6u] = (mat3x2(_43._m0._m0, _43._m0._m1, _43._m0._m2) * _40._m0).x;
    _27[5u] = _34._m0[1u].y;
    _27[4u] = _37._m0[0u].w;
    _27[3u] = _31._m0._m1;
    _27[2u] = _31._m0._m0.x;
    _31._m0._m1 = 4.0;
    _27[1u] = float(uint(_34._m0.length()));
    atomicExchange(_29, 2u);
}

