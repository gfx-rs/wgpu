// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

struct Flags {
    metal::bool2 inner;
};
typedef uint type_2[1];

kernel void main_(
  device type_2& output [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    metal::bool4 four = metal::bool4(false);
    Flags flags = {};
    metal::uint3 ints = metal::uint3(0u);
    uint i = output[0];
    four = metal::select(four, metal::bool4(true), metal::uint4(i) == metal::uint4(0u, 1u, 2u, 3u));
    uint _e13 = output[1];
    four = metal::select(four, metal::bool4(_e13 == 0u), metal::uint4(i + 1u) == metal::uint4(0u, 1u, 2u, 3u));
    bool _e20 = four[metal::min(unsigned(i), 3u)];
    flags.inner = metal::select(flags.inner, metal::bool2(_e20), metal::uint2(i) == metal::uint2(0u, 1u));
    four.y = true;
    ints[metal::min(unsigned(i), 2u)] = 1u;
    bool _e31 = four.x;
    bool _e35 = flags.inner.y;
    uint _e39 = ints.z;
    output[2] = (static_cast<uint>(_e31) + static_cast<uint>(_e35)) + _e39;
    return;
}
