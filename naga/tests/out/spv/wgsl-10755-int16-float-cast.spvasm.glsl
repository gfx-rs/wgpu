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

float _14 = 1.5;
vec2 _16 = vec2(1.5, -1.5);
float16_t _18 = float16_t(1.5);
f16vec3 _20 = f16vec3(float16_t(1.5), float16_t(-1.5), float16_t(40000.0));

void main()
{
}

