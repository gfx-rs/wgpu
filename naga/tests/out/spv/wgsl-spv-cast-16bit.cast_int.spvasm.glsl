#version 460
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer _6_5
{
    uint _m0[];
} _5;

void main()
{
    _5._m0[0u] = uint(uint16_t(gl_LocalInvocationIndex));
    _5._m0[1u] = uint(uint16_t(int16_t(gl_LocalInvocationIndex)));
}

