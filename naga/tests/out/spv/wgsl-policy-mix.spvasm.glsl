#version 460
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct InStorage
{
    vec4 a[10];
};

struct InUniform
{
    vec4 a[20];
};

const float _34[40] = float[](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

layout(set = 0, binding = 0, std430) readonly buffer in_storage
{
    InStorage _m0;
} in_storage_1;

layout(set = 0, binding = 1, std140) uniform in_uniform
{
    InUniform _m0;
} in_uniform_1;

layout(set = 0, binding = 2) uniform texture2DArray image_2d_array;

shared float in_workgroup[30];

void main()
{
    vec4 _70 = vec4(0.0);
    int i = 0;
    vec4 in_function[2] = vec4[](vec4(0.0), vec4(0.0));
    ivec2 c = ivec2(0);
    uint zero_init_index = 0u;
    int l = 0;
    zero_init_index = gl_LocalInvocationIndex;
    for (;;)
    {
        if (zero_init_index >= 30u)
        {
            break;
        }
        in_workgroup[min(zero_init_index, 29u)] = 0.0;
        zero_init_index++;
        continue;
    }
    barrier();
    c = ivec2(1, 2);
    i = 3;
    l = 4;
    in_function = vec4[](vec4(0.7070000171661376953125, 0.0, 0.0, 1.0), vec4(0.0, 0.7070000171661376953125, 0.0, 1.0));
    ivec3 _105 = ivec3(c, i);
    vec4 _117;
    if (uint(l) < uint(textureQueryLevels(image_2d_array)))
    {
        if (all(lessThan(uvec3(_105), uvec3(textureSize(image_2d_array, l)))))
        {
            _117 = texelFetch(image_2d_array, _105, l);
        }
        else
        {
            _117 = vec4(0.0);
        }
    }
    else
    {
        _117 = vec4(0.0);
    }
    _70 = ((((in_storage_1._m0.a[i] + in_uniform_1._m0.a[i]) + _117) + vec4(in_workgroup[min(uint(i), 29u)])) + vec4(_34[min(uint(i), 39u)])) + in_function[min(uint(i), 1u)];
}

