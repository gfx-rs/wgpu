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
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main()
{
    vec2 _185 = vec2(0.0);
    f16vec2 _170 = f16vec2(float16_t(0.0));
    double _156 = 0.0lf;
    float _143 = 0.0;
    float _130 = 0.0;
    float16_t _118 = float16_t(0.0);
    int64_t _105 = 0l;
    uint64_t _93 = 0ul;
    int64_t _81 = 0l;
    i64vec2 _213 = i64vec2(0l);
    uint64_t _68 = 0ul;
    u64vec2 _200 = u64vec2(0ul);
    int _53 = 0;
    ivec2 _188 = ivec2(0);
    uvec2 _172 = uvec2(0u);
    int64_t _158 = 0l;
    uint64_t _145 = 0ul;
    int _133 = 0;
    uint _120 = 0u;
    int64_t _107 = 0l;
    uint64_t _95 = 0ul;
    int64_t _83 = 0l;
    dvec2 _215 = dvec2(0.0lf);
    uint64_t _71 = 0ul;
    dvec2 _202 = dvec2(0.0lf);
    int _56 = 0;
    vec2 _190 = vec2(0.0);
    f16vec2 _175 = f16vec2(float16_t(0.0));
    double _160 = 0.0lf;
    double _147 = 0.0lf;
    float _135 = 0.0;
    float16_t _122 = float16_t(0.0);
    uint64_t _109 = 0ul;
    int _97 = 0;
    uint64_t _85 = 0ul;
    u64vec2 _217 = u64vec2(0ul);
    int _73 = 0;
    ivec2 _205 = ivec2(0);
    uint _58 = 0u;
    uvec2 _192 = uvec2(0u);
    i64vec2 _177 = i64vec2(0l);
    uint64_t _162 = 0ul;
    int _150 = 0;
    uint _137 = 0u;
    int64_t _124 = 0l;
    uint64_t _111 = 0ul;
    int _99 = 0;
    uint64_t _87 = 0ul;
    int _75 = 0;
    dvec2 _207 = dvec2(0.0lf);
    uint _61 = 0u;
    vec2 _194 = vec2(0.0);
    f16vec2 _180 = f16vec2(float16_t(0.0));
    f16vec2 _164 = f16vec2(float16_t(0.0));
    double _152 = 0.0lf;
    float _139 = 0.0;
    float16_t _126 = float16_t(0.0);
    float16_t _113 = float16_t(0.0);
    uint _101 = 0u;
    int64_t _89 = 0l;
    uint _77 = 0u;
    uvec2 _209 = uvec2(0u);
    int64_t _63 = 0l;
    i64vec2 _196 = i64vec2(0l);
    u64vec2 _182 = u64vec2(0ul);
    ivec2 _167 = ivec2(0);
    uint _154 = 0u;
    int64_t _141 = 0l;
    uint64_t _128 = 0ul;
    int _116 = 0;
    uint _103 = 0u;
    int64_t _91 = 0l;
    uint _79 = 0u;
    dvec2 _211 = dvec2(0.0lf);
    int64_t _66 = 0l;
    vec2 _198 = vec2(0.0);
    _53 = -65504;
    _56 = 65504;
    _58 = 0u;
    _61 = 65504u;
    _63 = -65504l;
    _66 = 65504l;
    _68 = 0ul;
    _71 = 65504ul;
    _73 = int(0x80000000);
    _75 = 2147483520;
    _77 = 0u;
    _79 = 4294967040u;
    _81 = int64_t(0x8000000000000000ul);
    _83 = 9223371487098961920l;
    _85 = 0ul;
    _87 = 18446742974197923840ul;
    _89 = int64_t(0x8000000000000000ul);
    _91 = 9223372036854774784l;
    _93 = 0ul;
    _95 = 18446744073709549568ul;
    _97 = int(0x80000000);
    _99 = 2147483647;
    _101 = 0u;
    _103 = 4294967295u;
    _105 = int64_t(0x8000000000000000ul);
    _107 = 9223372036854774784l;
    _109 = 0ul;
    _111 = 18446744073709549568ul;
    _113 = float16_t(1.0);
    _116 = int(clamp(_113, float16_t(-65504.0), float16_t(65504.0)));
    _118 = float16_t(1.0);
    _120 = uint(clamp(_118, float16_t(0.0), float16_t(65504.0)));
    _122 = float16_t(1.0);
    _124 = int64_t(clamp(_122, float16_t(-65504.0), float16_t(65504.0)));
    _126 = float16_t(1.0);
    _128 = uint64_t(clamp(_126, float16_t(0.0), float16_t(65504.0)));
    _130 = 1.0;
    _133 = int(clamp(_130, -2147483648.0, 2147483520.0));
    _135 = 1.0;
    _137 = uint(clamp(_135, 0.0, 4294967040.0));
    _139 = 1.0;
    _141 = int64_t(clamp(_139, -9223372036854775808.0, 9223371487098961920.0));
    _143 = 1.0;
    _145 = uint64_t(clamp(_143, 0.0, 18446742974197923840.0));
    _147 = 1.0lf;
    _150 = int(clamp(_147, -2147483648.0lf, 2147483647.0lf));
    _152 = 1.0lf;
    _154 = uint(clamp(_152, 0.0lf, 4294967295.0lf));
    _156 = 1.0lf;
    _158 = int64_t(clamp(_156, -9223372036854775808.0lf, 9223372036854774784.0lf));
    _160 = 1.0lf;
    _162 = uint64_t(clamp(_160, 0.0lf, 18446744073709549568.0lf));
    _164 = f16vec2(float16_t(1.0), float16_t(2.0));
    _167 = ivec2(clamp(_164, f16vec2(float16_t(-65504.0)), f16vec2(float16_t(65504.0))));
    _170 = f16vec2(float16_t(1.0), float16_t(2.0));
    _172 = uvec2(clamp(_170, f16vec2(float16_t(0.0)), f16vec2(float16_t(65504.0))));
    _175 = f16vec2(float16_t(1.0), float16_t(2.0));
    _177 = i64vec2(clamp(_175, f16vec2(float16_t(-65504.0)), f16vec2(float16_t(65504.0))));
    _180 = f16vec2(float16_t(1.0), float16_t(2.0));
    _182 = u64vec2(clamp(_180, f16vec2(float16_t(0.0)), f16vec2(float16_t(65504.0))));
    _185 = vec2(1.0, 2.0);
    _188 = ivec2(clamp(_185, vec2(-2147483648.0), vec2(2147483520.0)));
    _190 = vec2(1.0, 2.0);
    _192 = uvec2(clamp(_190, vec2(0.0), vec2(4294967040.0)));
    _194 = vec2(1.0, 2.0);
    _196 = i64vec2(clamp(_194, vec2(-9223372036854775808.0), vec2(9223371487098961920.0)));
    _198 = vec2(1.0, 2.0);
    _200 = u64vec2(clamp(_198, vec2(0.0), vec2(18446742974197923840.0)));
    _202 = dvec2(1.0lf, 2.0lf);
    _205 = ivec2(clamp(_202, dvec2(-2147483648.0lf), dvec2(2147483647.0lf)));
    _207 = dvec2(1.0lf, 2.0lf);
    _209 = uvec2(clamp(_207, dvec2(0.0lf), dvec2(4294967295.0lf)));
    _211 = dvec2(1.0lf, 2.0lf);
    _213 = i64vec2(clamp(_211, dvec2(-9223372036854775808.0lf), dvec2(9223372036854774784.0lf)));
    _215 = dvec2(1.0lf, 2.0lf);
    _217 = u64vec2(clamp(_215, dvec2(0.0lf), dvec2(18446744073709549568.0lf)));
}

