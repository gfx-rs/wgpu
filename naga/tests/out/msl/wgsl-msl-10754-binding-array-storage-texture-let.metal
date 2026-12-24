// language: metal3.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

template <typename T>
struct NagaArgumentBufferWrapper {
    T inner;
};

metal::float4 load(
    metal::texture2d<float, metal::access::read> image,
    metal::uint2 pixel
) {
    metal::float4 _e2 = image.read(metal::uint2(pixel));
    return _e2;
}

struct main_Input {
};
[[max_total_threads_per_threadgroup(1)]] kernel void main_(
  metal::uint3 id [[thread_position_in_grid]]
, constant NagaArgumentBufferWrapper<metal::texture2d<float, metal::access::read>>* t_read [[user(fake0)]]
, constant NagaArgumentBufferWrapper<metal::texture2d<float, metal::access::write>>* t_write [[user(fake0)]]
, constant NagaArgumentBufferWrapper<metal::texture2d<float, metal::access::read_write>>* t_read_write [[user(fake0)]]
) {
    metal::texture2d<float, metal::access::read> src = t_read[id.z].inner;
    metal::texture2d<float, metal::access::write> dst = t_write[1].inner;
    metal::texture2d<float, metal::access::read_write> rw = t_read_write[2].inner;
    metal::float4 _e10 = load(src, id.xy);
    dst.write(_e10, metal::uint2(id.xy));
    metal::float4 _e13 = rw.read(metal::uint2(id.xy));
    rw.write(_e13, metal::uint2(id.xy));
    return;
}
