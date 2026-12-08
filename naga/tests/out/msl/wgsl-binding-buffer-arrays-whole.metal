// language: metal3.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct Region {
    float a;
    float b;
};
template <typename T>
struct NagaArgumentBufferWrapper {
    T inner;
};
struct FragmentIn {
    uint index;
};

struct main_Input {
    uint index [[user(loc0), flat]];
};
struct main_Output {
    metal::float4 member [[color(0)]];
};
fragment main_Output main_(
  main_Input varyings [[stage_in]]
, device NagaArgumentBufferWrapper<device Region*>* regions [[buffer(0)]]
, device NagaArgumentBufferWrapper<device Region*>* regions_rw [[buffer(1)]]
) {
    Region region = {};
    const FragmentIn fragment_in = { varyings.index };
    uint index = fragment_in.index;
    Region _e5 = *regions[index].inner;
    region = _e5;
    Region first = *regions[0].inner;
    *regions_rw[index].inner = first;
    Region _e14 = region;
    *regions_rw[1].inner = _e14;
    float _e17 = region.a;
    float _e20 = region.b;
    return main_Output { metal::float4(_e17, _e20, first.a, first.b) };
}
