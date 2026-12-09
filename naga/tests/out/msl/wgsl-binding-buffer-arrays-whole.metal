// language: metal3.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct Region {
    float a;
    float b;
};
struct RegionRw {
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
, device NagaArgumentBufferWrapper<device RegionRw*>* regions_rw [[buffer(1)]]
) {
    Region region = {};
    const FragmentIn fragment_in = { varyings.index };
    uint index = fragment_in.index;
    Region _e5 = *regions[index].inner;
    region = _e5;
    Region first = *regions[0].inner;
    RegionRw second = *regions_rw[2].inner;
    *regions_rw[index].inner = RegionRw {first.a, first.b};
    *regions_rw[1].inner = second;
    float _e21 = region.a;
    float _e24 = region.b;
    return main_Output { metal::float4(_e21, _e24, first.a + second.a, first.b + second.b) };
}
