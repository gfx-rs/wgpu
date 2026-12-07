#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;


void main() {
    ivec2 vec[4] = ivec2[4](ivec2(0), ivec2(0), ivec2(0), ivec2(0));
    mat2x2 mat[4] = mat2x2[4](mat2x2(0.0), mat2x2(0.0), mat2x2(0.0), mat2x2(0.0));
    int arr1d[4] = int[4](0, 0, 0, 0);
    int arr2d[4][4] = int[4][4](int[4](0, 0, 0, 0), int[4](0, 0, 0, 0), int[4](0, 0, 0, 0), int[4](0, 0, 0, 0));
    int arr3d[4][4][4] = int[4][4][4](int[4][4](int[4](0, 0, 0, 0), int[4](0, 0, 0, 0), int[4](0, 0, 0, 0), int[4](0, 0, 0, 0)), int[4][4](int[4](0, 0, 0, 0), int[4](0, 0, 0, 0), int[4](0, 0, 0, 0), int[4](0, 0, 0, 0)), int[4][4](int[4](0, 0, 0, 0), int[4](0, 0, 0, 0), int[4](0, 0, 0, 0), int[4](0, 0, 0, 0)), int[4][4](int[4](0, 0, 0, 0), int[4](0, 0, 0, 0), int[4](0, 0, 0, 0), int[4](0, 0, 0, 0)));
    uint i = 0u;
    int arr[4] = int[4](0, 0, 0, 0);
    uint i_1 = 0u;
    uint i_2 = 0u;
    uint i_3 = 0u;
    uint j = 0u;
    uint i_4 = 0u;
    uint j_1 = 0u;
    uint i_5 = 0u;
    int a[4] = int[4](0, 0, 0, 0);
    uint i_6 = 0u;
    int b[4] = int[4](0, 0, 0, 0);
    uint i_7 = 0u;
    i = 1u;
    arr = int[4](1, 2, 3, 4);
    i_1 = 1u;
    i_2 = 1u;
    i_3 = 1u;
    j = 2u;
    i_4 = 1u;
    j_1 = 2u;
    i_5 = 1u;
    a = int[4](1, 2, 3, 4);
    int _e30[4] = a;
    i_6 = 5u;
    b = int[4](0, 0, 0, 0);
    b = _e30;
    i_7 = 1u;
    return;
}

