// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

short naga_f2i16(float value) {
    return static_cast<short>(metal::clamp(value, -32768.0, 32767.0));
}

ushort naga_f2u16(float value) {
    return static_cast<ushort>(metal::clamp(value, 0.0, 65535.0));
}

metal::short2 naga_f2i16(metal::float2 value) {
    return static_cast<metal::short2>(metal::clamp(value, -32768.0, 32767.0));
}

metal::ushort2 naga_f2u16(metal::float2 value) {
    return static_cast<metal::ushort2>(metal::clamp(value, 0.0, 65535.0));
}

short naga_f2i16(half value) {
    return static_cast<short>(metal::clamp(value, -32768.0h, 32752.0h));
}

ushort naga_f2u16(half value) {
    return static_cast<ushort>(metal::clamp(value, 0.0h, 65504.0h));
}

metal::short3 naga_f2i16(metal::half3 value) {
    return static_cast<metal::short3>(metal::clamp(value, -32768.0h, 32752.0h));
}

metal::ushort3 naga_f2u16(metal::half3 value) {
    return static_cast<metal::ushort3>(metal::clamp(value, 0.0h, 65504.0h));
}


kernel void main_(
) {
    float f = 1.5;
    metal::float2 f2_ = metal::float2(1.5, -1.5);
    half h = 1.5h;
    metal::half3 h3_ = metal::half3(1.5h, -1.5h, 40000.0h);
    short i_f = {};
    ushort u_f = {};
    metal::short2 i_f2_ = {};
    metal::ushort2 u_f2_ = {};
    short i_h = {};
    ushort u_h = {};
    metal::short3 i_h3_ = {};
    metal::ushort3 u_h3_ = {};
    float _e1 = f;
    i_f = naga_f2i16(_e1);
    float _e5 = f;
    u_f = naga_f2u16(_e5);
    metal::float2 _e9 = f2_;
    i_f2_ = naga_f2i16(_e9);
    metal::float2 _e13 = f2_;
    u_f2_ = naga_f2u16(_e13);
    half _e17 = h;
    i_h = naga_f2i16(_e17);
    half _e21 = h;
    u_h = naga_f2u16(_e21);
    metal::half3 _e25 = h3_;
    i_h3_ = naga_f2i16(_e25);
    metal::half3 _e29 = h3_;
    u_h3_ = naga_f2u16(_e29);
    return;
}
