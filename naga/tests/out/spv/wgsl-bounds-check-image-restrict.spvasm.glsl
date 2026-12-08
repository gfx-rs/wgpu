#version 460
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform texture1D image_1d;
layout(set = 0, binding = 1) uniform texture2D image_2d;
layout(set = 0, binding = 2) uniform texture2DArray image_2d_array;
layout(set = 0, binding = 3) uniform texture3D image_3d;
layout(set = 0, binding = 4) uniform texture2DMS image_multisampled_2d;
layout(set = 0, binding = 5, rgba8) uniform writeonly image1D image_storage_1d;
layout(set = 0, binding = 6, rgba8) uniform writeonly image2D image_storage_2d;
layout(set = 0, binding = 7, rgba8) uniform writeonly image2DArray image_storage_2d_array;
layout(set = 0, binding = 8, rgba8) uniform writeonly image3D image_storage_3d;

layout(location = 0) out vec4 _38;

void main()
{
    ivec3 coords = ivec3(0);
    ivec2 coords_1 = ivec2(0);
    ivec2 coords_2 = ivec2(0);
    vec4 value = vec4(0.0);
    int _sample = 0;
    int level = 0;
    int level_1 = 0;
    vec4 _80 = vec4(0.0);
    ivec2 coords_3 = ivec2(0);
    ivec2 coords_4 = ivec2(0);
    int coords_5 = 0;
    vec4 value_1 = vec4(0.0);
    int array_index = 0;
    uint array_index_1 = 0u;
    ivec2 coords_6 = ivec2(0);
    vec4 _101 = vec4(0.0);
    vec4 _95 = vec4(0.0);
    vec4 _88 = vec4(0.0);
    ivec2 coords_7 = ivec2(0);
    uint index = 0u;
    int level_2 = 0;
    int level_3 = 0;
    vec4 value_2 = vec4(0.0);
    vec4 value_3 = vec4(0.0);
    vec4 value_4 = vec4(0.0);
    int coords_8 = 0;
    ivec2 coords_9 = ivec2(0);
    ivec3 coords_10 = ivec3(0);
    int index_1 = 0;
    int level_4 = 0;
    vec4 _71 = vec4(0.0);
    vec4 _63 = vec4(0.0);
    coords_5 = 0;
    level_3 = 0;
    int _133 = int(min(uint(level_3), uint(textureQueryLevels(image_1d) - 1)));
    _63 = texelFetch(image_1d, int(min(uint(coords_5), uint(textureSize(image_1d, _133) - 1))), _133);
    coords_4 = ivec2(0);
    level_2 = 0;
    int _142 = int(min(uint(level_2), uint(textureQueryLevels(image_2d) - 1)));
    _71 = texelFetch(image_2d, ivec2(min(uvec2(coords_4), uvec2(textureSize(image_2d, _142) - ivec2(1)))), _142);
    coords_3 = ivec2(0);
    index = 0u;
    level_4 = 0;
    int _155 = int(min(uint(level_4), uint(textureQueryLevels(image_2d_array) - 1)));
    _80 = texelFetch(image_2d_array, ivec3(min(uvec3(ivec3(coords_3, int(index))), uvec3(textureSize(image_2d_array, _155) - ivec3(1)))), _155);
    coords_7 = ivec2(0);
    index_1 = 0;
    level_1 = 0;
    int _167 = int(min(uint(level_1), uint(textureQueryLevels(image_2d_array) - 1)));
    _88 = texelFetch(image_2d_array, ivec3(min(uvec3(ivec3(coords_7, index_1)), uvec3(textureSize(image_2d_array, _167) - ivec3(1)))), _167);
    coords_10 = ivec3(0);
    level = 0;
    int _177 = int(min(uint(level), uint(textureQueryLevels(image_3d) - 1)));
    _95 = texelFetch(image_3d, ivec3(min(uvec3(coords_10), uvec3(textureSize(image_3d, _177) - ivec3(1)))), _177);
    coords_9 = ivec2(0);
    _sample = 0;
    _101 = texelFetch(image_multisampled_2d, ivec2(min(uvec2(coords_9), uvec2(textureSize(image_multisampled_2d) - ivec2(1)))), int(min(uint(_sample), uint(textureSamples(image_multisampled_2d) - 1))));
    coords_8 = 0;
    value = vec4(0.0);
    imageStore(image_storage_1d, coords_8, value);
    coords_6 = ivec2(0);
    value_4 = vec4(0.0);
    imageStore(image_storage_2d, coords_6, value_4);
    coords_2 = ivec2(0);
    array_index_1 = 0u;
    value_3 = vec4(0.0);
    imageStore(image_storage_2d_array, ivec3(coords_2, int(array_index_1)), value_3);
    coords_1 = ivec2(0);
    array_index = 0;
    value_2 = vec4(0.0);
    imageStore(image_storage_2d_array, ivec3(coords_1, array_index), value_2);
    coords = ivec3(0);
    value_1 = vec4(0.0);
    imageStore(image_storage_3d, coords, value_1);
    _38 = vec4(0.0);
}

