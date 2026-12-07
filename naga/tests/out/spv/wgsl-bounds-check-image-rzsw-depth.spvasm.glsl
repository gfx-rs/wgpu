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
    vec4 _78;
    if (uint(level_1) < uint(textureQueryLevels(image_depth_2d)))
    {
        if (all(lessThan(uvec2(coords_1), uvec2(textureSize(image_depth_2d, level_1)))))
        {
            _78 = texelFetch(image_depth_2d, coords_1, level_1);
        }
        else
        {
            _78 = vec4(0.0);
        }
    }
    else
    {
        _78 = vec4(0.0);
    }
    _37 = _78.x;
    coords = ivec2(0);
    index = 0u;
    level_2 = 0;
    ivec3 _85 = ivec3(coords, int(index));
    vec4 _96;
    if (uint(level_2) < uint(textureQueryLevels(image_depth_2d_array)))
    {
        if (all(lessThan(uvec3(_85), uvec3(textureSize(image_depth_2d_array, level_2)))))
        {
            _96 = texelFetch(image_depth_2d_array, _85, level_2);
        }
        else
        {
            _96 = vec4(0.0);
        }
    }
    else
    {
        _96 = vec4(0.0);
    }
    _47 = _96.x;
    coords_2 = ivec2(0);
    index_1 = 0;
    level = 0;
    ivec3 _101 = ivec3(coords_2, index_1);
    vec4 _111;
    if (uint(level) < uint(textureQueryLevels(image_depth_2d_array)))
    {
        if (all(lessThan(uvec3(_101), uvec3(textureSize(image_depth_2d_array, level)))))
        {
            _111 = texelFetch(image_depth_2d_array, _101, level);
        }
        else
        {
            _111 = vec4(0.0);
        }
    }
    else
    {
        _111 = vec4(0.0);
    }
    _55 = _111.x;
    coords_3 = ivec2(0);
    _sample = 0;
    vec4 _124;
    if (uint(_sample) < uint(textureSamples(image_depth_multisampled_2d)))
    {
        if (all(lessThan(uvec2(coords_3), uvec2(textureSize(image_depth_multisampled_2d)))))
        {
            _124 = texelFetch(image_depth_multisampled_2d, coords_3, _sample);
        }
        else
        {
            _124 = vec4(0.0);
        }
    }
    else
    {
        _124 = vec4(0.0);
    }
    _61 = _124.x;
    _19 = vec4(0.0);
}

