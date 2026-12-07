// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


kernel void main_(
) {
    metal::float2 local = {};
    int local_1 = {};
    uint local_2 = {};
    local = metal::fma(metal::float2(2.0, 2.0), metal::float2(0.5, 0.5), metal::float2(0.5, 0.5));
    metal::float2 a = local;
    local_1 = 32;
    int b = local_1;
    uint _e16 = ( + ((3u) << 24 >> 24) * ((4u) << 24 >> 24) + ((3u) << 16 >> 24) * ((4u) << 16 >> 24) + ((3u) << 8 >> 24) * ((4u) << 8 >> 24) + ((3u) >> 24) * ((4u) >> 24));
    uint _e18 = 7u + _e16;
    uint _e20 = 8u + _e16;
    local_2 = ( + ((_e18) << 24 >> 24) * ((_e20) << 24 >> 24) + ((_e18) << 16 >> 24) * ((_e20) << 16 >> 24) + ((_e18) << 8 >> 24) * ((_e20) << 8 >> 24) + ((_e18) >> 24) * ((_e20) >> 24));
    uint c = local_2;
    return;
}
