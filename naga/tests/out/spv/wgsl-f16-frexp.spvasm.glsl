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

struct _9
{
    float16_t _m0;
    int _m1;
};

struct _12
{
    f16vec2 _m0;
    ivec2 _m1;
};

struct _15
{
    f16vec3 _m0;
    ivec3 _m1;
};

struct _18
{
    f16vec4 _m0;
    ivec4 _m1;
};

layout(set = 0, binding = 0, std430) buffer _20_19
{
    float16_t _m0[4];
} _19;

layout(set = 0, binding = 1, std430) buffer _23_22
{
    int _m0[4];
} _22;

void main()
{
    _9 _37;
    _37._m0 = frexp(_19._m0[0u], _37._m1);
    _12 _39;
    _39._m0 = frexp(f16vec2(_19._m0[0u]), _39._m1);
    _15 _41;
    _41._m0 = frexp(f16vec3(_19._m0[0u]), _41._m1);
    _18 _43;
    _43._m0 = frexp(f16vec4(_19._m0[0u]), _43._m1);
    _19._m0[0u] = _37._m0;
    _19._m0[1u] = _39._m0.x;
    _19._m0[2u] = _41._m0.y;
    _19._m0[3u] = _43._m0.z;
    _22._m0[0u] = _37._m1;
    _22._m0[1u] = _39._m1.x;
    _22._m0[2u] = _41._m1.y;
    _22._m0[3u] = _43._m1.z;
}

