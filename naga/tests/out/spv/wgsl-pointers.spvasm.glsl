#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer DynamicArray
{
    uint arr[];
} dynamic_array;

void main()
{
    uint v = 0u;
    int i = 0;
    int i_1 = 0;
    mat2 v_1 = mat2(vec2(0.0), vec2(0.0));
    uint v_2 = 0u;
    v_1 = mat2(vec2(0.0), vec2(0.0));
    v_1[0u] = vec2(10.0);
    i = 1;
    v_2 = 1u;
    dynamic_array.arr[i] += v_2;
    i_1 = 1;
    v = 1u;
    dynamic_array.arr[i_1] += v;
}

