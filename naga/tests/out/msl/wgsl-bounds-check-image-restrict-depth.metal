// language: metal1.2
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


struct fragment_shaderOutput {
    metal::float4 member [[color(0)]];
};
fragment fragment_shaderOutput fragment_shader(
  metal::depth2d<float, metal::access::sample> image_depth_2d [[user(fake0)]]
, metal::depth2d_array<float, metal::access::sample> image_depth_2d_array [[user(fake0)]]
, metal::depth2d_ms<float, metal::access::read> image_depth_multisampled_2d [[user(fake0)]]
) {
    metal::int2 coords = {};
    int level = {};
    float local = {};
    metal::int2 coords_1 = {};
    uint index = {};
    int level_1 = {};
    float local_1 = {};
    metal::int2 coords_2 = {};
    int index_1 = {};
    int level_2 = {};
    float local_2 = {};
    metal::int2 coords_3 = {};
    int _sample = {};
    float local_3 = {};
    coords = metal::int2 {};
    metal::int2 _e16 = coords;
    level = 0;
    int _e18 = level;
    uint clamped_lod_e20 = metal::min(uint(_e18), image_depth_2d.get_num_mip_levels() - 1);
    float _e20 = image_depth_2d.read(metal::min(metal::uint2(_e16), metal::uint2(image_depth_2d.get_width(clamped_lod_e20), image_depth_2d.get_height(clamped_lod_e20)) - 1), clamped_lod_e20);
    local = _e20;
    coords_1 = metal::int2 {};
    metal::int2 _e23 = coords_1;
    index = 0u;
    uint _e25 = index;
    level_1 = 0;
    int _e27 = level_1;
    uint clamped_lod_e29 = metal::min(uint(_e27), image_depth_2d_array.get_num_mip_levels() - 1);
    float _e29 = image_depth_2d_array.read(metal::min(metal::uint2(_e23), metal::uint2(image_depth_2d_array.get_width(clamped_lod_e29), image_depth_2d_array.get_height(clamped_lod_e29)) - 1), metal::min(uint(_e25), image_depth_2d_array.get_array_size() - 1), clamped_lod_e29);
    local_1 = _e29;
    coords_2 = metal::int2 {};
    metal::int2 _e32 = coords_2;
    index_1 = 0;
    int _e34 = index_1;
    level_2 = 0;
    int _e36 = level_2;
    uint clamped_lod_e38 = metal::min(uint(_e36), image_depth_2d_array.get_num_mip_levels() - 1);
    float _e38 = image_depth_2d_array.read(metal::min(metal::uint2(_e32), metal::uint2(image_depth_2d_array.get_width(clamped_lod_e38), image_depth_2d_array.get_height(clamped_lod_e38)) - 1), metal::min(uint(_e34), image_depth_2d_array.get_array_size() - 1), clamped_lod_e38);
    local_2 = _e38;
    coords_3 = metal::int2 {};
    metal::int2 _e41 = coords_3;
    _sample = 0;
    int _e43 = _sample;
    float _e45 = image_depth_multisampled_2d.read(metal::min(metal::uint2(_e41), metal::uint2(image_depth_multisampled_2d.get_width(), image_depth_multisampled_2d.get_height()) - 1), metal::min(uint(_e43), image_depth_multisampled_2d.get_num_samples() - 1));
    local_3 = _e45;
    return fragment_shaderOutput { metal::float4(0.0, 0.0, 0.0, 0.0) };
}
