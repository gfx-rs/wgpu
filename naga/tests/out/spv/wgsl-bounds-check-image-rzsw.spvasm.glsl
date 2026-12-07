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
    vec4 _139;
    if (uint(level_3) < uint(textureQueryLevels(image_1d)))
    {
        if (uint(coords_5) < uint(textureSize(image_1d, level_3)))
        {
            _139 = texelFetch(image_1d, coords_5, level_3);
        }
        else
        {
            _139 = vec4(0.0);
        }
    }
    else
    {
        _139 = vec4(0.0);
    }
    _63 = _139;
    coords_4 = ivec2(0);
    level_2 = 0;
    vec4 _152;
    if (uint(level_2) < uint(textureQueryLevels(image_2d)))
    {
        if (all(lessThan(uvec2(coords_4), uvec2(textureSize(image_2d, level_2)))))
        {
            _152 = texelFetch(image_2d, coords_4, level_2);
        }
        else
        {
            _152 = vec4(0.0);
        }
    }
    else
    {
        _152 = vec4(0.0);
    }
    _71 = _152;
    coords_3 = ivec2(0);
    index = 0u;
    level_4 = 0;
    ivec3 _157 = ivec3(coords_3, int(index));
    vec4 _168;
    if (uint(level_4) < uint(textureQueryLevels(image_2d_array)))
    {
        if (all(lessThan(uvec3(_157), uvec3(textureSize(image_2d_array, level_4)))))
        {
            _168 = texelFetch(image_2d_array, _157, level_4);
        }
        else
        {
            _168 = vec4(0.0);
        }
    }
    else
    {
        _168 = vec4(0.0);
    }
    _80 = _168;
    coords_7 = ivec2(0);
    index_1 = 0;
    level_1 = 0;
    ivec3 _172 = ivec3(coords_7, index_1);
    vec4 _182;
    if (uint(level_1) < uint(textureQueryLevels(image_2d_array)))
    {
        if (all(lessThan(uvec3(_172), uvec3(textureSize(image_2d_array, level_1)))))
        {
            _182 = texelFetch(image_2d_array, _172, level_1);
        }
        else
        {
            _182 = vec4(0.0);
        }
    }
    else
    {
        _182 = vec4(0.0);
    }
    _88 = _182;
    coords_10 = ivec3(0);
    level = 0;
    vec4 _194;
    if (uint(level) < uint(textureQueryLevels(image_3d)))
    {
        if (all(lessThan(uvec3(coords_10), uvec3(textureSize(image_3d, level)))))
        {
            _194 = texelFetch(image_3d, coords_10, level);
        }
        else
        {
            _194 = vec4(0.0);
        }
    }
    else
    {
        _194 = vec4(0.0);
    }
    _95 = _194;
    coords_9 = ivec2(0);
    _sample = 0;
    vec4 _206;
    if (uint(_sample) < uint(textureSamples(image_multisampled_2d)))
    {
        if (all(lessThan(uvec2(coords_9), uvec2(textureSize(image_multisampled_2d)))))
        {
            _206 = texelFetch(image_multisampled_2d, coords_9, _sample);
        }
        else
        {
            _206 = vec4(0.0);
        }
    }
    else
    {
        _206 = vec4(0.0);
    }
    _101 = _206;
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

