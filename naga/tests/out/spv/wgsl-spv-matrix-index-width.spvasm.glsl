#version 460
#if defined(GL_ARB_gpu_shader_int64)
#extension GL_ARB_gpu_shader_int64 : require
#else
#error No extension available for 64-bit integers.
#endif
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;

struct _8
{
    vec2 _m0;
    vec2 _m1;
    vec2 _m2;
    vec2 _m3;
};

layout(set = 0, binding = 0, std140) uniform _10_9
{
    _8 _m0;
} _9;

layout(set = 0, binding = 1, std430) buffer _13_12
{
    vec2 _m0[];
} _12;

mat4x2 _31(_8 _32)
{
    return mat4x2(_32._m0, _32._m1, _32._m2, _32._m3);
}

vec2 _15(mat4x2 _16, uint _17)
{
    vec2 _30;
    switch (_17)
    {
        case 0u:
        {
            _30 = _16[0];
            break;
        }
        case 1u:
        {
            _30 = _16[1];
            break;
        }
        case 2u:
        {
            _30 = _16[2];
            break;
        }
        case 3u:
        {
            _30 = _16[3];
            break;
        }
        default:
        {
            break; // unreachable workaround
        }
    }
    return _30;
}

void main()
{
    _12._m0[0u] = _15(_31(_9._m0), uint(uint64_t(gl_LocalInvocationIndex)));
    _12._m0[1u] = _15(_31(_9._m0), uint(int64_t(int(gl_LocalInvocationIndex))));
    _12._m0[2u] = _15(_31(_9._m0), uint(uint16_t(gl_LocalInvocationIndex)));
    _12._m0[3u] = _15(_31(_9._m0), uint(uint16_t(int16_t(gl_LocalInvocationIndex))));
}

