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


uint test_textureDimensions_1d(
    int level,
    metal::texture1d<float, metal::access::sample> image_1d
) {
    return image_1d.get_width();
}

metal::uint2 test_textureDimensions_2d(
    int level_1,
    metal::texture2d<float, metal::access::sample> image_2d
) {
    return (uint(level_1) < image_2d.get_num_mip_levels() ? metal::uint2(image_2d.get_width(level_1), image_2d.get_height(level_1)) : DefaultConstructible());
}

metal::uint2 test_textureDimensions_2d_array(
    int level_2,
    metal::texture2d_array<float, metal::access::sample> image_2d_array
) {
    return (uint(level_2) < image_2d_array.get_num_mip_levels() ? metal::uint2(image_2d_array.get_width(level_2), image_2d_array.get_height(level_2)) : DefaultConstructible());
}

metal::uint2 test_textureDimensions_cube(
    int level_3,
    metal::texturecube<float, metal::access::sample> image_cube
) {
    return (uint(level_3) < image_cube.get_num_mip_levels() ? metal::uint2(image_cube.get_width(level_3)) : DefaultConstructible());
}

metal::uint2 test_textureDimensions_cube_array(
    int level_4,
    metal::texturecube_array<float, metal::access::sample> image_cube_array
) {
    return (uint(level_4) < image_cube_array.get_num_mip_levels() ? metal::uint2(image_cube_array.get_width(level_4)) : DefaultConstructible());
}

metal::uint3 test_textureDimensions_3d(
    int level_5,
    metal::texture3d<float, metal::access::sample> image_3d
) {
    return (uint(level_5) < image_3d.get_num_mip_levels() ? metal::uint3(image_3d.get_width(level_5), image_3d.get_height(level_5), image_3d.get_depth(level_5)) : DefaultConstructible());
}

metal::uint2 test_textureDimensions_depth_2d(
    int level_6,
    metal::depth2d<float, metal::access::sample> image_depth_2d
) {
    return (uint(level_6) < image_depth_2d.get_num_mip_levels() ? metal::uint2(image_depth_2d.get_width(level_6), image_depth_2d.get_height(level_6)) : DefaultConstructible());
}

struct fragment_shaderOutput {
    metal::float4 member [[color(0)]];
};
fragment fragment_shaderOutput fragment_shader(
  metal::texture1d<float, metal::access::sample> image_1d [[user(fake0)]]
, metal::texture2d<float, metal::access::sample> image_2d [[user(fake0)]]
, metal::texture2d_array<float, metal::access::sample> image_2d_array [[user(fake0)]]
, metal::texturecube<float, metal::access::sample> image_cube [[user(fake0)]]
, metal::texturecube_array<float, metal::access::sample> image_cube_array [[user(fake0)]]
, metal::texture3d<float, metal::access::sample> image_3d [[user(fake0)]]
, metal::depth2d<float, metal::access::sample> image_depth_2d [[user(fake0)]]
) {
    uint _e1 = test_textureDimensions_1d(0, image_1d);
    metal::uint2 _e3 = test_textureDimensions_2d(0, image_2d);
    metal::uint2 _e5 = test_textureDimensions_2d_array(0, image_2d_array);
    metal::uint2 _e7 = test_textureDimensions_cube(0, image_cube);
    metal::uint2 _e9 = test_textureDimensions_cube_array(0, image_cube_array);
    metal::uint3 _e11 = test_textureDimensions_3d(0, image_3d);
    metal::uint2 _e13 = test_textureDimensions_depth_2d(0, image_depth_2d);
    return fragment_shaderOutput { metal::float4(0.0, 0.0, 0.0, 0.0) };
}
