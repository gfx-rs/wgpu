#version 460
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform texture2D image_depth_2d;
layout(set = 0, binding = 1) uniform texture2DArray image_depth_2d_array;
layout(set = 0, binding = 2) uniform texture2DMS image_depth_multisampled_2d;

layout(location = 0) out vec4 _19;

void main()
{
    int _sample = 0;
    int level = 0;
    float _47 = 0.0;
    ivec2 coords = ivec2(0);
    ivec2 coords_1 = ivec2(0);
    float _61 = 0.0;
    float _55 = 0.0;
    ivec2 coords_2 = ivec2(0);
    uint index = 0u;
    int level_1 = 0;
    ivec2 coords_3 = ivec2(0);
    int index_1 = 0;
    int level_2 = 0;
    float _37 = 0.0;
    coords_1 = ivec2(0);
    level_1 = 0;
    int _69 = int(min(uint(level_1), uint(textureQueryLevels(image_depth_2d) - 1)));
    _37 = texelFetch(image_depth_2d, ivec2(min(uvec2(coords_1), uvec2(textureSize(image_depth_2d, _69) - ivec2(1)))), _69).x;
    coords = ivec2(0);
    index = 0u;
    level_2 = 0;
    int _84 = int(min(uint(level_2), uint(textureQueryLevels(image_depth_2d_array) - 1)));
    _47 = texelFetch(image_depth_2d_array, ivec3(min(uvec3(ivec3(coords, int(index))), uvec3(textureSize(image_depth_2d_array, _84) - ivec3(1)))), _84).x;
    coords_2 = ivec2(0);
    index_1 = 0;
    level = 0;
    int _97 = int(min(uint(level), uint(textureQueryLevels(image_depth_2d_array) - 1)));
    _55 = texelFetch(image_depth_2d_array, ivec3(min(uvec3(ivec3(coords_2, index_1)), uvec3(textureSize(image_depth_2d_array, _97) - ivec3(1)))), _97).x;
    coords_3 = ivec2(0);
    _sample = 0;
    _61 = texelFetch(image_depth_multisampled_2d, ivec2(min(uvec2(coords_3), uvec2(textureSize(image_depth_multisampled_2d) - ivec2(1)))), int(min(uint(_sample), uint(textureSamples(image_depth_multisampled_2d) - 1)))).x;
    _19 = vec4(0.0);
}

