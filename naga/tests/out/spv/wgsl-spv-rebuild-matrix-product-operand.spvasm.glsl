#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _10
{
    mat2x3 _m0;
    mat3x2 _m1;
    mat3 _m2;
    mat4x3 _m3;
    vec3 _m4;
};

layout(set = 0, binding = 0, std430) buffer _13_12
{
    _10 _m0;
} _12;

void main()
{
    _12._m0._m2 = _12._m0._m2 * _12._m0._m2;
    _12._m0._m4 = _12._m0._m3 * vec4(_12._m0._m4, 1.0);
    _12._m0._m0 = _12._m0._m0 * 2.0;
    _12._m0._m2 = mat2x3(_12._m0._m0[0], _12._m0._m0[1]) * _12._m0._m1;
    _12._m0._m0 = mat3(_12._m0._m2[0], _12._m0._m2[1], _12._m0._m2[2]) * _12._m0._m0;
    _12._m0._m1 = mat3x2(_12._m0._m1[0], _12._m0._m1[1], _12._m0._m1[2]) * _12._m0._m2;
    _12._m0._m3 = mat3(_12._m0._m2[0], _12._m0._m2[1], _12._m0._m2[2]) * _12._m0._m3;
    mat2x3 _92 = transpose(_12._m0._m1);
    _12._m0._m2 = mat2x3(_92[0], _92[1]) * transpose(_12._m0._m0);
}

