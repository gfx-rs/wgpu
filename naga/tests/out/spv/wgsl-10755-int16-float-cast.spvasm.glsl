#version 460
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

float _20 = 1.5;
vec2 _22 = vec2(1.5, -1.5);
float16_t _24 = float16_t(1.5);
f16vec3 _26 = f16vec3(float16_t(1.5), float16_t(-1.5), float16_t(40000.0));

void main()
{
    i16vec3 _47 = i16vec3(0);
    u16vec2 _40 = u16vec2(0);
    int16_t _31 = 0s;
    u16vec3 _50 = u16vec3(0);
    int16_t _43 = 0s;
    uint16_t _34 = 0us;
    uint16_t _45 = 0us;
    i16vec2 _37 = i16vec2(0);
    _31 = int16_t(clamp(_20, -32768.0, 32767.0));
    _34 = uint16_t(clamp(_20, 0.0, 65535.0));
    _37 = i16vec2(clamp(_22, vec2(-32768.0), vec2(32767.0)));
    _40 = u16vec2(clamp(_22, vec2(0.0), vec2(65535.0)));
    _43 = int16_t(clamp(_24, float16_t(-32768.0), float16_t(32752.0)));
    _45 = uint16_t(clamp(_24, float16_t(0.0), float16_t(65504.0)));
    _47 = i16vec3(clamp(_26, f16vec3(float16_t(-32768.0)), f16vec3(float16_t(32752.0))));
    _50 = u16vec3(clamp(_26, f16vec3(float16_t(0.0)), f16vec3(float16_t(65504.0))));
}

