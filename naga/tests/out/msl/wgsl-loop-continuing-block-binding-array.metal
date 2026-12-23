// language: metal3.1
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

template <typename T>
struct NagaArgumentBufferWrapper {
    T inner;
};

[[max_total_threads_per_threadgroup(1)]] kernel void main_(
  constant NagaArgumentBufferWrapper<metal::texture2d<float, metal::access::sample>>* textures [[user(fake0)]]
, device float& sum [[user(fake0)]]
) {
    int i = 0;
    int _e3 = {};
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            float _e9 = sum;
            metal::float4 _e12 = textures[_e3].inner.read(metal::uint2(metal::int2 {}), 0);
            sum = _e9 + _e12.x;
            int _e15 = i;
            if (_e15 == 4) {
                break;
            }
        }
        loop_init = false;
        _e3 = i;
        metal::texture2d<float, metal::access::sample> tex = textures[_e3].inner;
        int _e5 = i;
        i = as_type<int>(as_type<uint>(_e5) + as_type<uint>(1));
    }
    return;
}
