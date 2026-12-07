// language: metal1.2
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;
struct DefaultConstructible {
    template<typename T>
    operator T() && {
        return T {};
    }
};


struct fragment_shaderOutput {
    metal::float4 member [[color(0)]];
};
fragment fragment_shaderOutput fragment_shader(
  metal::texture1d<float, metal::access::sample> image_1d [[user(fake0)]]
, metal::texture2d<float, metal::access::sample> image_2d [[user(fake0)]]
, metal::texture2d_array<float, metal::access::sample> image_2d_array [[user(fake0)]]
, metal::texture3d<float, metal::access::sample> image_3d [[user(fake0)]]
, metal::texture2d_ms<float, metal::access::read> image_multisampled_2d [[user(fake0)]]
, metal::texture1d<float, metal::access::write> image_storage_1d [[user(fake0)]]
, metal::texture2d<float, metal::access::write> image_storage_2d [[user(fake0)]]
, metal::texture2d_array<float, metal::access::write> image_storage_2d_array [[user(fake0)]]
, metal::texture3d<float, metal::access::write> image_storage_3d [[user(fake0)]]
) {
    int coords = {};
    int level = {};
    metal::float4 local = {};
    metal::int2 coords_1 = {};
    int level_1 = {};
    metal::float4 local_1 = {};
    metal::int2 coords_2 = {};
    uint index = {};
    int level_2 = {};
    metal::float4 local_2 = {};
    metal::int2 coords_3 = {};
    int index_1 = {};
    int level_3 = {};
    metal::float4 local_3 = {};
    metal::int3 coords_4 = {};
    int level_4 = {};
    metal::float4 local_4 = {};
    metal::int2 coords_5 = {};
    int _sample = {};
    metal::float4 local_5 = {};
    int coords_6 = {};
    metal::float4 value = {};
    metal::int2 coords_7 = {};
    metal::float4 value_1 = {};
    metal::int2 coords_8 = {};
    uint array_index = {};
    metal::float4 value_2 = {};
    metal::int2 coords_9 = {};
    int array_index_1 = {};
    metal::float4 value_3 = {};
    metal::int3 coords_10 = {};
    metal::float4 value_4 = {};
    coords = 0;
    int _e32 = coords;
    level = 0;
    int _e34 = level;
    metal::float4 _e36 = (uint(_e34) < image_1d.get_num_mip_levels() && uint(_e32) < image_1d.get_width() ? image_1d.read(uint(_e32)): DefaultConstructible());
    local = _e36;
    coords_1 = metal::int2 {};
    metal::int2 _e39 = coords_1;
    level_1 = 0;
    int _e41 = level_1;
    metal::float4 _e43 = (uint(_e41) < image_2d.get_num_mip_levels() && metal::all(metal::uint2(_e39) < metal::uint2(image_2d.get_width(_e41), image_2d.get_height(_e41))) ? image_2d.read(metal::uint2(_e39), _e41): DefaultConstructible());
    local_1 = _e43;
    coords_2 = metal::int2 {};
    metal::int2 _e46 = coords_2;
    index = 0u;
    uint _e48 = index;
    level_2 = 0;
    int _e50 = level_2;
    metal::float4 _e52 = (uint(_e50) < image_2d_array.get_num_mip_levels() && uint(_e48) < image_2d_array.get_array_size() && metal::all(metal::uint2(_e46) < metal::uint2(image_2d_array.get_width(_e50), image_2d_array.get_height(_e50))) ? image_2d_array.read(metal::uint2(_e46), _e48, _e50): DefaultConstructible());
    local_2 = _e52;
    coords_3 = metal::int2 {};
    metal::int2 _e55 = coords_3;
    index_1 = 0;
    int _e57 = index_1;
    level_3 = 0;
    int _e59 = level_3;
    metal::float4 _e61 = (uint(_e59) < image_2d_array.get_num_mip_levels() && uint(_e57) < image_2d_array.get_array_size() && metal::all(metal::uint2(_e55) < metal::uint2(image_2d_array.get_width(_e59), image_2d_array.get_height(_e59))) ? image_2d_array.read(metal::uint2(_e55), _e57, _e59): DefaultConstructible());
    local_3 = _e61;
    coords_4 = metal::int3 {};
    metal::int3 _e64 = coords_4;
    level_4 = 0;
    int _e66 = level_4;
    metal::float4 _e68 = (uint(_e66) < image_3d.get_num_mip_levels() && metal::all(metal::uint3(_e64) < metal::uint3(image_3d.get_width(_e66), image_3d.get_height(_e66), image_3d.get_depth(_e66))) ? image_3d.read(metal::uint3(_e64), _e66): DefaultConstructible());
    local_4 = _e68;
    coords_5 = metal::int2 {};
    metal::int2 _e71 = coords_5;
    _sample = 0;
    int _e73 = _sample;
    metal::float4 _e75 = (uint(_e73) < image_multisampled_2d.get_num_samples() && metal::all(metal::uint2(_e71) < metal::uint2(image_multisampled_2d.get_width(), image_multisampled_2d.get_height())) ? image_multisampled_2d.read(metal::uint2(_e71), _e73): DefaultConstructible());
    local_5 = _e75;
    coords_6 = 0;
    int _e78 = coords_6;
    value = metal::float4 {};
    metal::float4 _e80 = value;
    image_storage_1d.write(_e80, uint(_e78));
    coords_7 = metal::int2 {};
    metal::int2 _e83 = coords_7;
    value_1 = metal::float4 {};
    metal::float4 _e85 = value_1;
    image_storage_2d.write(_e85, metal::uint2(_e83));
    coords_8 = metal::int2 {};
    metal::int2 _e88 = coords_8;
    array_index = 0u;
    uint _e90 = array_index;
    value_2 = metal::float4 {};
    metal::float4 _e92 = value_2;
    image_storage_2d_array.write(_e92, metal::uint2(_e88), _e90);
    coords_9 = metal::int2 {};
    metal::int2 _e95 = coords_9;
    array_index_1 = 0;
    int _e97 = array_index_1;
    value_3 = metal::float4 {};
    metal::float4 _e99 = value_3;
    image_storage_2d_array.write(_e99, metal::uint2(_e95), _e97);
    coords_10 = metal::int3 {};
    metal::int3 _e102 = coords_10;
    value_4 = metal::float4 {};
    metal::float4 _e104 = value_4;
    image_storage_3d.write(_e104, metal::uint3(_e102));
    return fragment_shaderOutput { metal::float4(0.0, 0.0, 0.0, 0.0) };
}
