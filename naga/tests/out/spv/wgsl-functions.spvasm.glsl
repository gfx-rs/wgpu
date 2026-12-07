#version 460
#extension GL_EXT_spirv_intrinsics : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

spirv_instruction (extensions = ["SPV_KHR_integer_dot_product"], capabilities = [6019, 6018], id = 4451)
uint spvUDot_uint_uint_uint(uint arg0, uint arg1, spirv_literal uint packedFormat);

void main()
{
    vec2 _19 = vec2(0.0);
    int _22 = 0;
    uint _25 = 0u;
    vec2 _29 = fma(vec2(2.0), vec2(0.5), vec2(0.5));
    _19 = _29;
    _22 = 32;
    uint _32 = spvUDot_uint_uint_uint(3u, 4u, 0);
    _25 = spvUDot_uint_uint_uint(7u + _32, 8u + _32, 0);
}

