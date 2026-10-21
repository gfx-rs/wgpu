#version 460
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform texture1D image_1d;
layout(set = 0, binding = 1) uniform texture2D image_2d;
layout(set = 0, binding = 2) uniform texture2DArray image_2d_array;
layout(set = 0, binding = 3) uniform texture3D image_3d;
layout(set = 0, binding = 4) uniform texture2DMS image_multisampled_2d;
layout(set = 0, binding = 5) uniform texture2D image_depth_2d;
layout(set = 0, binding = 6) uniform texture2DArray image_depth_2d_array;

layout(location = 0) out vec4 _161;

vec4 test_textureLoad_1d(uint coords, uint level)
{
    int _41 = int(min(level, uint(textureQueryLevels(image_1d) - 1)));
    return texelFetch(image_1d, int(min(coords, (uint(textureSize(image_1d, _41)) - 1u))), _41);
}

vec4 test_textureLoad_2d(uvec2 coords, uint level)
{
    int _56 = int(min(level, uint(textureQueryLevels(image_2d) - 1)));
    return texelFetch(image_2d, ivec2(min(coords, (uvec2(textureSize(image_2d, _56)) - uvec2(1u)))), _56);
}

vec4 test_textureLoad_2d_array_u(uvec2 coords, uint index, uint level)
{
    int _73 = int(min(level, uint(textureQueryLevels(image_2d_array) - 1)));
    return texelFetch(image_2d_array, ivec3(min(uvec3(coords, index), (uvec3(textureSize(image_2d_array, _73)) - uvec3(1u)))), _73);
}

vec4 test_textureLoad_2d_array_s(uvec2 coords, int index, uint level)
{
    int _91 = int(min(level, uint(textureQueryLevels(image_2d_array) - 1)));
    return texelFetch(image_2d_array, ivec3(min(uvec3(coords, uint(index)), (uvec3(textureSize(image_2d_array, _91)) - uvec3(1u)))), _91);
}

vec4 test_textureLoad_3d(uvec3 coords, uint level)
{
    int _106 = int(min(level, uint(textureQueryLevels(image_3d) - 1)));
    return texelFetch(image_3d, ivec3(min(coords, (uvec3(textureSize(image_3d, _106)) - uvec3(1u)))), _106);
}

vec4 test_textureLoad_multisampled_2d(uvec2 coords, uint _sample)
{
    return texelFetch(image_multisampled_2d, ivec2(min(coords, (uvec2(textureSize(image_multisampled_2d)) - uvec2(1u)))), int(min(_sample, uint(textureSamples(image_multisampled_2d) - 1))));
}

float test_textureLoad_depth_2d(uvec2 coords, uint level)
{
    int _135 = int(min(level, uint(textureQueryLevels(image_depth_2d) - 1)));
    return texelFetch(image_depth_2d, ivec2(min(coords, (uvec2(textureSize(image_depth_2d, _135)) - uvec2(1u)))), _135).x;
}

float test_textureLoad_depth_2d_array(uvec2 coords, uint index, uint level)
{
    int _153 = int(min(level, uint(textureQueryLevels(image_depth_2d_array) - 1)));
    return texelFetch(image_depth_2d_array, ivec3(min(uvec3(coords, index), (uvec3(textureSize(image_depth_2d_array, _153)) - uvec3(1u)))), _153).x;
}

void main()
{
    _161 = vec4(0.0);
}

