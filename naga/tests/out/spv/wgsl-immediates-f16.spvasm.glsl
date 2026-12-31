///////////////////////////////////
// Entry point: "members" (comp) //
///////////////////////////////////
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

struct _5
{
    float16_t _m0;
    f16vec3 _m1;
};

struct _11
{
    float16_t _m0;
    float _m1;
    int _m2;
    uint _m3;
    uint64_t _m4;
    _5 _m5;
    f16mat2x3 _m6;
};

layout(push_constant, std430) uniform _15_17
{
    uint _m0[14];
} _17;

layout(push_constant, std430) uniform _102_101
{
    vec4 _m0;
} _101;

layout(push_constant, std430) uniform _105_107
{
    uint _m0[1];
} _107;

_11 _18()
{
    return _11(unpackFloat2x16(_17._m0[0u]).x, uintBitsToFloat(_17._m0[1u]), int(_17._m0[2u]), _17._m0[3u], packUint2x32(uvec2(_17._m0[4u], _17._m0[5u])), _5(unpackFloat2x16(_17._m0[6u]).x, f16vec3(unpackFloat2x16(_17._m0[8u]).x, unpackFloat2x16(_17._m0[8u]).y, unpackFloat2x16(_17._m0[9u]).x)), f16mat2x3(f16vec3(unpackFloat2x16(_17._m0[10u]).x, unpackFloat2x16(_17._m0[10u]).y, unpackFloat2x16(_17._m0[11u]).x), f16vec3(unpackFloat2x16(_17._m0[12u]).x, unpackFloat2x16(_17._m0[12u]).y, unpackFloat2x16(_17._m0[13u]).x)));
}

f16vec3 _115(f16mat2x3 _116, uint _117)
{
    f16vec3 _125;
    switch (_117)
    {
        case 0u:
        {
            _125 = _116[0];
            break;
        }
        default:
        {
            _125 = _116[1];
            break;
        }
    }
    return _125;
}

void main()
{
    float16_t _144 = float16_t(0.0);
    float16_t _136 = float16_t(0.0);
    f16vec3 _142 = f16vec3(float16_t(0.0));
    _11 _133 = _11(float16_t(0.0), 0.0, 0, 0u, 0ul, _5(float16_t(0.0), f16vec3(float16_t(0.0))), f16mat2x3(f16vec3(float16_t(0.0)), f16vec3(float16_t(0.0))));
    f16vec3 _139 = f16vec3(float16_t(0.0));
    _133 = _18();
    _136 = _18()._m5._m1.z;
    _139 = _18()._m6[1];
    _142 = _115(_18()._m6, gl_LocalInvocationIndex);
    _144 = _115(_18()._m6, gl_LocalInvocationIndex)[min(gl_LocalInvocationIndex, 2u)];
}


////////////////////////////////////////
// Entry point: "regular_type" (frag) //
////////////////////////////////////////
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

struct _5
{
    float16_t _m0;
    f16vec3 _m1;
};

struct _11
{
    float16_t _m0;
    float _m1;
    int _m2;
    uint _m3;
    uint64_t _m4;
    _5 _m5;
    f16mat2x3 _m6;
};

layout(push_constant, std430) uniform _15_17
{
    uint _m0[14];
} _17;

layout(push_constant, std430) uniform _102_101
{
    vec4 _m0;
} _101;

layout(push_constant, std430) uniform _105_107
{
    uint _m0[1];
} _107;

layout(location = 0) out vec4 _168;

void main()
{
    _168 = _101._m0;
}


///////////////////////////////////////
// Entry point: "bare_scalar" (frag) //
///////////////////////////////////////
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

struct _5
{
    float16_t _m0;
    f16vec3 _m1;
};

struct _11
{
    float16_t _m0;
    float _m1;
    int _m2;
    uint _m3;
    uint64_t _m4;
    _5 _m5;
    f16mat2x3 _m6;
};

layout(push_constant, std430) uniform _15_17
{
    uint _m0[14];
} _17;

layout(push_constant, std430) uniform _102_101
{
    vec4 _m0;
} _101;

layout(push_constant, std430) uniform _105_107
{
    uint _m0[1];
} _107;

layout(location = 0) out vec4 _176;

float16_t _108()
{
    return unpackFloat2x16(_107._m0[0u]).x;
}

void main()
{
    _176 = vec4(float(_108()));
}

