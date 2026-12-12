// language: metal3.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

template <typename T>
struct NagaArgumentBufferWrapper {
    T inner;
};

void copy(
    uint index,
    metal::uint2 pixel,
    constant NagaArgumentBufferWrapper<metal::texture2d<float, metal::access::read>>* textures_read,
    constant NagaArgumentBufferWrapper<metal::texture2d<float, metal::access::write>>* textures_write,
    constant NagaArgumentBufferWrapper<metal::texture2d<float, metal::access::read_write>>* textures_read_write
) {
    metal::texture2d<float, metal::access::read> src = textures_read[index].inner;
    metal::texture2d<float, metal::access::write> dst = textures_write[1].inner;
    metal::texture2d<float, metal::access::read_write> rw = textures_read_write[2].inner;
    metal::float4 _e8 = src.read(metal::uint2(pixel));
    dst.write(_e8, metal::uint2(pixel));
    metal::float4 _e9 = rw.read(metal::uint2(pixel));
    rw.write(_e9, metal::uint2(pixel));
    return;
}

struct main_Input {
};
[[max_total_threads_per_threadgroup(1)]] kernel void main_(
  metal::uint3 id [[thread_position_in_grid]]
, constant NagaArgumentBufferWrapper<metal::texture2d<float, metal::access::read>>* textures_read [[user(fake0)]]
, constant NagaArgumentBufferWrapper<metal::texture2d<float, metal::access::write>>* textures_write [[user(fake0)]]
, constant NagaArgumentBufferWrapper<metal::texture2d<float, metal::access::read_write>>* textures_read_write [[user(fake0)]]
) {
    copy(id.z, id.xy, textures_read, textures_write, textures_read_write);
    return;
}
