#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, rgba8) uniform writeonly image2DArray _5;

void main()
{
    imageStore(_5, ivec3(ivec2(0), int(uvec3(imageSize(_5)).z - 1u)), vec4(1.0));
}

