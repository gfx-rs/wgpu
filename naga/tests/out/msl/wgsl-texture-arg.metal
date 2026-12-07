// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


struct main_Output {
    metal::float4 member [[color(0)]];
};
fragment main_Output main_(
  metal::texture2d<float, metal::access::sample> Texture [[user(fake0)]]
, metal::sampler Sampler [[user(fake0)]]
) {
    metal::float4 local = {};
    metal::float4 _e5 = Texture.sample(Sampler, metal::float2(0.0, 0.0));
    local = _e5;
    metal::float4 _e7 = local;
    return main_Output { _e7 };
}
