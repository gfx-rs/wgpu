#version 460
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_spirv_intrinsics : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _8
{
    f16vec4 _m0;
    f16vec2 _m1;
    float16_t _m2;
    vec4 _m3;
};

layout(set = 0, binding = 0, std140) uniform _10_9
{
    _8 _m0;
} _9;

layout(set = 0, binding = 1, std430) buffer _13_12
{
    _8 _m0;
} _12;

spirv_instruction(set = "GLSL.std.450", id = 79) float16_t spvNMin(float16_t, float16_t);
spirv_instruction(set = "GLSL.std.450", id = 79) f16vec2 spvNMin(f16vec2, f16vec2);
spirv_instruction(set = "GLSL.std.450", id = 79) f16vec3 spvNMin(f16vec3, f16vec3);
spirv_instruction(set = "GLSL.std.450", id = 79) f16vec4 spvNMin(f16vec4, f16vec4);
spirv_instruction(set = "GLSL.std.450", id = 80) float16_t spvNMax(float16_t, float16_t);
spirv_instruction(set = "GLSL.std.450", id = 80) f16vec2 spvNMax(f16vec2, f16vec2);
spirv_instruction(set = "GLSL.std.450", id = 80) f16vec3 spvNMax(f16vec3, f16vec3);
spirv_instruction(set = "GLSL.std.450", id = 80) f16vec4 spvNMax(f16vec4, f16vec4);

void main()
{
    _12._m0._m0 = spvNMax(spvNMin(_9._m0._m0, f16vec4(float16_t(1.0))), f16vec4(float16_t(0.0)));
    _12._m0._m1 = spvNMax(spvNMin(_9._m0._m1, f16vec2(float16_t(1.0))), f16vec2(float16_t(0.0)));
    _12._m0._m2 = clamp(_9._m0._m2, float16_t(0.0), float16_t(1.0));
    _12._m0._m3 = clamp(_9._m0._m3, vec4(0.0), vec4(1.0));
}

