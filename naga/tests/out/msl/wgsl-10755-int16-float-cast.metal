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
    float _e1 = f;
    short i_f = naga_f2i16(_e1);
    float _e4 = f;
    ushort u_f = naga_f2u16(_e4);
    metal::float2 _e7 = f2_;
    metal::short2 i_f2_ = naga_f2i16(_e7);
    metal::float2 _e10 = f2_;
    metal::ushort2 u_f2_ = naga_f2u16(_e10);
    half _e13 = h;
    short i_h = naga_f2i16(_e13);
    half _e16 = h;
    ushort u_h = naga_f2u16(_e16);
    metal::half3 _e19 = h3_;
    metal::short3 i_h3_ = naga_f2i16(_e19);
    metal::half3 _e22 = h3_;
    metal::ushort3 u_h3_ = naga_f2u16(_e22);
    return;
}
