// language: metal2.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


kernel void main_(
) {
    uint local = {};
    uint _e2 = ( + ((3u) << 24 >> 24) * ((4u) << 24 >> 24) + ((3u) << 16 >> 24) * ((4u) << 16 >> 24) + ((3u) << 8 >> 24) * ((4u) << 8 >> 24) + ((3u) >> 24) * ((4u) >> 24));
    uint _e4 = 7u + _e2;
    uint _e6 = 8u + _e2;
    local = ( + ((_e4) << 24 >> 24) * ((_e6) << 24 >> 24) + ((_e4) << 16 >> 24) * ((_e6) << 16 >> 24) + ((_e4) << 8 >> 24) * ((_e6) << 8 >> 24) + ((_e4) >> 24) * ((_e6) >> 24));
    uint c = local;
    return;
}
