// language: metal1.2
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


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
    metal::float4 _e36 = image_1d.read(metal::min(uint(_e32), image_1d.get_width() - 1));
    local = _e36;
    coords_1 = metal::int2 {};
    metal::int2 _e39 = coords_1;
    level_1 = 0;
    int _e41 = level_1;
    uint clamped_lod_e43 = metal::min(uint(_e41), image_2d.get_num_mip_levels() - 1);
    metal::float4 _e43 = image_2d.read(metal::min(metal::uint2(_e39), metal::uint2(image_2d.get_width(clamped_lod_e43), image_2d.get_height(clamped_lod_e43)) - 1), clamped_lod_e43);
    local_1 = _e43;
    coords_2 = metal::int2 {};
    metal::int2 _e46 = coords_2;
    index = 0u;
    uint _e48 = index;
    level_2 = 0;
    int _e50 = level_2;
    uint clamped_lod_e52 = metal::min(uint(_e50), image_2d_array.get_num_mip_levels() - 1);
    metal::float4 _e52 = image_2d_array.read(metal::min(metal::uint2(_e46), metal::uint2(image_2d_array.get_width(clamped_lod_e52), image_2d_array.get_height(clamped_lod_e52)) - 1), metal::min(uint(_e48), image_2d_array.get_array_size() - 1), clamped_lod_e52);
    local_2 = _e52;
    coords_3 = metal::int2 {};
    metal::int2 _e55 = coords_3;
    index_1 = 0;
    int _e57 = index_1;
    level_3 = 0;
    int _e59 = level_3;
    uint clamped_lod_e61 = metal::min(uint(_e59), image_2d_array.get_num_mip_levels() - 1);
    metal::float4 _e61 = image_2d_array.read(metal::min(metal::uint2(_e55), metal::uint2(image_2d_array.get_width(clamped_lod_e61), image_2d_array.get_height(clamped_lod_e61)) - 1), metal::min(uint(_e57), image_2d_array.get_array_size() - 1), clamped_lod_e61);
    local_3 = _e61;
    coords_4 = metal::int3 {};
    metal::int3 _e64 = coords_4;
    level_4 = 0;
    int _e66 = level_4;
    uint clamped_lod_e68 = metal::min(uint(_e66), image_3d.get_num_mip_levels() - 1);
    metal::float4 _e68 = image_3d.read(metal::min(metal::uint3(_e64), metal::uint3(image_3d.get_width(clamped_lod_e68), image_3d.get_height(clamped_lod_e68), image_3d.get_depth(clamped_lod_e68)) - 1), clamped_lod_e68);
    local_4 = _e68;
    coords_5 = metal::int2 {};
    metal::int2 _e71 = coords_5;
    _sample = 0;
    int _e73 = _sample;
    metal::float4 _e75 = image_multisampled_2d.read(metal::min(metal::uint2(_e71), metal::uint2(image_multisampled_2d.get_width(), image_multisampled_2d.get_height()) - 1), metal::min(uint(_e73), image_multisampled_2d.get_num_samples() - 1));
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
