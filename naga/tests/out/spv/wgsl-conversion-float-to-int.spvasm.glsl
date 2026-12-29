#version 460
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
#if defined(GL_ARB_gpu_shader_int64)
#extension GL_ARB_gpu_shader_int64 : require
#else
#error No extension available for 64-bit integers.
#endif
#extension GL_EXT_spirv_intrinsics : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

spirv_instruction(set = "GLSL.std.450", id = 81) float16_t spvNClamp(float16_t, float16_t, float16_t);
spirv_instruction(set = "GLSL.std.450", id = 81) f16vec2 spvNClamp(f16vec2, f16vec2, f16vec2);
spirv_instruction(set = "GLSL.std.450", id = 81) f16vec3 spvNClamp(f16vec3, f16vec3, f16vec3);
spirv_instruction(set = "GLSL.std.450", id = 81) f16vec4 spvNClamp(f16vec4, f16vec4, f16vec4);
spirv_instruction(set = "GLSL.std.450", id = 81) float spvNClamp(float, float, float);
spirv_instruction(set = "GLSL.std.450", id = 81) vec2 spvNClamp(vec2, vec2, vec2);
spirv_instruction(set = "GLSL.std.450", id = 81) vec3 spvNClamp(vec3, vec3, vec3);
spirv_instruction(set = "GLSL.std.450", id = 81) vec4 spvNClamp(vec4, vec4, vec4);
spirv_instruction(set = "GLSL.std.450", id = 81) double spvNClamp(double, double, double);
spirv_instruction(set = "GLSL.std.450", id = 81) dvec2 spvNClamp(dvec2, dvec2, dvec2);
spirv_instruction(set = "GLSL.std.450", id = 81) dvec3 spvNClamp(dvec3, dvec3, dvec3);
spirv_instruction(set = "GLSL.std.450", id = 81) dvec4 spvNClamp(dvec4, dvec4, dvec4);

void _24()
{
    int64_t _73 = 9223372036854774784l;
    uint _70 = 0u;
    uint64_t _67 = 18446744073709549568ul;
    int64_t _64 = int64_t(0x8000000000000000ul);
    int64_t _61 = 9223371487098961920l;
    uint _58 = 0u;
    uint64_t _55 = 65504ul;
    int64_t _50 = -65504l;
    int _46 = 65504;
    uint64_t _75 = 18446744073709549568ul;
    int64_t _72 = int64_t(0x8000000000000000ul);
    int _69 = 2147483647;
    uint64_t _66 = 0ul;
    uint64_t _63 = 18446742974197923840ul;
    int64_t _60 = int64_t(0x8000000000000000ul);
    int _57 = 2147483520;
    uint64_t _53 = 0ul;
    uint _49 = 65504u;
    int _44 = -65504;
    uint64_t _74 = 0ul;
    uint _71 = 4294967295u;
    int _68 = int(0x80000000);
    int64_t _65 = 9223372036854774784l;
    uint64_t _62 = 0ul;
    uint _59 = 4294967040u;
    int _56 = int(0x80000000);
    int64_t _52 = 65504l;
    uint _47 = 0u;
}

int _79(float16_t _78)
{
    return int(spvNClamp(_78, float16_t(-65504.0), float16_t(65504.0)));
}

uint _86(float16_t _85)
{
    return uint(spvNClamp(_85, float16_t(0.0), float16_t(65504.0)));
}

int64_t _94(float16_t _93)
{
    return int64_t(spvNClamp(_93, float16_t(-65504.0), float16_t(65504.0)));
}

uint64_t _101(float16_t _100)
{
    return uint64_t(spvNClamp(_100, float16_t(0.0), float16_t(65504.0)));
}

int _108(float _107)
{
    return int(spvNClamp(_107, -2147483648.0, 2147483520.0));
}

uint _117(float _116)
{
    return uint(spvNClamp(_116, 0.0, 4294967040.0));
}

int64_t _126(float _125)
{
    return int64_t(spvNClamp(_125, -9223372036854775808.0, 9223371487098961920.0));
}

uint64_t _135(float _134)
{
    return uint64_t(spvNClamp(_134, 0.0, 18446742974197923840.0));
}

int _143(double _142)
{
    return int(spvNClamp(_142, -2147483648.0lf, 2147483647.0lf));
}

uint _152(double _151)
{
    return uint(spvNClamp(_151, 0.0lf, 4294967295.0lf));
}

int64_t _161(double _160)
{
    return int64_t(spvNClamp(_160, -9223372036854775808.0lf, 9223372036854774784.0lf));
}

uint64_t _170(double _169)
{
    return uint64_t(spvNClamp(_169, 0.0lf, 18446744073709549568.0lf));
}

ivec2 _178(f16vec2 _177)
{
    return ivec2(spvNClamp(_177, f16vec2(float16_t(-65504.0)), f16vec2(float16_t(65504.0))));
}

uvec2 _187(f16vec2 _186)
{
    return uvec2(spvNClamp(_186, f16vec2(float16_t(0.0)), f16vec2(float16_t(65504.0))));
}

i64vec2 _195(f16vec2 _194)
{
    return i64vec2(spvNClamp(_194, f16vec2(float16_t(-65504.0)), f16vec2(float16_t(65504.0))));
}

u64vec2 _202(f16vec2 _201)
{
    return u64vec2(spvNClamp(_201, f16vec2(float16_t(0.0)), f16vec2(float16_t(65504.0))));
}

ivec2 _209(vec2 _208)
{
    return ivec2(spvNClamp(_208, vec2(-2147483648.0), vec2(2147483520.0)));
}

uvec2 _218(vec2 _217)
{
    return uvec2(spvNClamp(_217, vec2(0.0), vec2(4294967040.0)));
}

i64vec2 _227(vec2 _226)
{
    return i64vec2(spvNClamp(_226, vec2(-9223372036854775808.0), vec2(9223371487098961920.0)));
}

u64vec2 _236(vec2 _235)
{
    return u64vec2(spvNClamp(_235, vec2(0.0), vec2(18446742974197923840.0)));
}

ivec2 _244(dvec2 _243)
{
    return ivec2(spvNClamp(_243, dvec2(-2147483648.0lf), dvec2(2147483647.0lf)));
}

uvec2 _253(dvec2 _252)
{
    return uvec2(spvNClamp(_252, dvec2(0.0lf), dvec2(4294967295.0lf)));
}

i64vec2 _262(dvec2 _261)
{
    return i64vec2(spvNClamp(_261, dvec2(-9223372036854775808.0lf), dvec2(9223372036854774784.0lf)));
}

u64vec2 _271(dvec2 _270)
{
    return u64vec2(spvNClamp(_270, dvec2(0.0lf), dvec2(18446744073709549568.0lf)));
}

void main()
{
    _24();
}

