#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _7
{
    float _m0;
    float _m1[2];
};

struct _8
{
    float _m0;
    float _m1[2];
    _7 _m2;
};

struct _9
{
    float _m0;
    float _m1;
};

struct _11
{
    float _m0;
    float _m1[2];
};

struct _12
{
    float _m0;
    float _m1[2];
    _11 _m2;
};

struct _13
{
    _12 _m0;
    float _m1[2];
    _9 _m2;
    float _m3;
};

layout(set = 0, binding = 0, std140) buffer _16_15
{
    _13 _m0;
} _15;

void _19()
{
    _8 _24 = _8(0.0, float[](0.0, 0.0), _7(0.0, float[](0.0, 0.0)));
    float _27[2] = float[](0.0, 0.0);
    _9 _30 = _9(0.0, 0.0);
    _24 = _8(_15._m0._m0._m0, float[](_15._m0._m0._m1[0], _15._m0._m0._m1[1]), _7(_15._m0._m0._m2._m0, float[](_15._m0._m0._m2._m1[0], _15._m0._m0._m2._m1[1])));
    _27 = float[](_15._m0._m1[0], _15._m0._m1[1]);
    _30 = _15._m0._m2;
    _15._m0._m3 = (((_24._m0 + _24._m1[1u]) + _24._m2._m1[1u]) + _27[1u]) + _30._m1;
}

void main()
{
    _19();
}

