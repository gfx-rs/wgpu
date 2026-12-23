#version 460
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _8
{
    float16_t _m0;
    int _m1;
};

struct _11
{
    f16vec2 _m0;
    ivec2 _m1;
};

struct _14
{
    f16vec3 _m0;
    ivec3 _m1;
};

struct _17
{
    f16vec4 _m0;
    ivec4 _m1;
};

struct _18
{
    float16_t _m0;
    float16_t _m1;
};

struct _19
{
    f16vec2 _m0;
    f16vec2 _m1;
};

struct _20
{
    f16vec3 _m0;
    f16vec3 _m1;
};

struct _21
{
    f16vec4 _m0;
    f16vec4 _m1;
};

layout(set = 0, binding = 0, std430) buffer _23_22
{
    float16_t _m0[];
} _22;

layout(set = 0, binding = 1, std430) buffer _26_25
{
    int _m0[];
} _25;

void main()
{
    float16_t _48 = float16_t(gl_LocalInvocationIndex) + float16_t(1.5);
    _8 _49;
    _49._m0 = frexp(_48, _49._m1);
    _11 _51;
    _51._m0 = frexp(f16vec2(_48, float16_t(2.0)), _51._m1);
    _14 _53;
    _53._m0 = frexp(f16vec3(_48, float16_t(2.0), float16_t(3.0)), _53._m1);
    _17 _55;
    _55._m0 = frexp(f16vec4(_48, float16_t(2.0), float16_t(3.0), float16_t(4.0)), _55._m1);
    _22._m0[0u] = ((_49._m0 + _51._m0.x) + _53._m0.y) + _55._m0.z;
    _25._m0[0u] = ((_49._m1 + _51._m1.x) + _53._m1.y) + _55._m1.z;
    _18 _80;
    _80._m0 = modf(_48, _80._m1);
    _19 _82;
    _82._m0 = modf(f16vec2(_48, float16_t(2.5)), _82._m1);
    _20 _84;
    _84._m0 = modf(f16vec3(_48, float16_t(2.5), float16_t(3.5)), _84._m1);
    _21 _86;
    _86._m0 = modf(f16vec4(_48, float16_t(2.5), float16_t(3.5), float16_t(4.5)), _86._m1);
    _22._m0[1u] = ((_80._m0 + _82._m1.x) + _84._m0.y) + _86._m1.z;
}

