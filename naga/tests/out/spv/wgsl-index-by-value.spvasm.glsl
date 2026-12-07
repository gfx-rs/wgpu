#version 460

const int _27[5] = int[](1, 2, 3, 4, 5);
const int _30[2][2] = int[][](int[](1, 2), int[](3, 4));

void main()
{
    uint _60 = 0u;
    int _53 = 0;
    int _47 = 0;
    int _39[5] = int[](0, 0, 0, 0, 0);
    vec4 _63 = vec4(0.0);
    int _55 = 0;
    int _49 = 0;
    int _42 = 0;
    float _57 = 0.0;
    int _51 = 0;
    int _45 = 0;
    _39 = _27;
    _42 = 6;
    int _69[5] = _39;
    _45 = _69[_42];
    _47 = 1;
    _49 = 2;
    _51 = _30[_47][_49];
    _53 = 1;
    _55 = 2;
    mat2 _81 = mat2(vec2(1.0, 2.0), vec2(3.0, 4.0));
    _57 = _81[_53][_55];
    _60 = uint(gl_VertexIndex);
    _63 = vec4(ivec4(_27[_60]));
    gl_Position = _63;
}

