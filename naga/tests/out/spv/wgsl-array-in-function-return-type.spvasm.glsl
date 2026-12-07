#version 460

layout(location = 0) out vec4 _11;

void main()
{
    float _23[2] = float[](0.0, 0.0);
    float _27[3][2] = float[][](float[](0.0, 0.0), float[](0.0, 0.0), float[](0.0, 0.0));
    float _20[2] = float[](0.0, 0.0);
    float _25[2] = float[](0.0, 0.0);
    _20 = float[](0.0, 0.0);
    _23 = float[](0.0, 0.0);
    _25 = float[](0.0, 0.0);
    _20 = float[](1.0, 2.0);
    _23 = float[](1.0, 2.0);
    _25 = float[](1.0, 2.0);
    _27 = float[][](_20, _23, _25);
    _11 = vec4(_27[0][0], _27[0][1], 0.0, 1.0);
}

