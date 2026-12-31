#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _9
{
    float _m0;
    float _m1;
    vec4 _m2;
    vec4 _m3;
    uvec4 _m4[7];
    uvec4 _m5[7];
};

layout(set = 0, binding = 0, std430) buffer _20_19
{
    _9 _m0;
} _19;

void _23()
{
    float _30 = _19._m0._m0;
    float _32 = _19._m0._m1;
    vec4 _35 = _19._m0._m2;
    vec4 _37 = _19._m0._m3;
    _19._m0._m4[0u].x = uint(!((_30 < _32) || (_30 > _32)));
    bvec4 _49 = lessThan(_35, _37);
    bvec4 _50 = greaterThan(_35, _37);
    _19._m0._m5[0u] = uvec4(not(bvec4(_49.x || _50.x, _49.y || _50.y, _49.z || _50.z, _49.w || _50.w)));
    _19._m0._m4[1u].x = uint(!(_30 == _32));
    _19._m0._m5[1u] = uvec4(not(equal(_35, _37)));
    _19._m0._m4[2u].x = uint(!(_30 >= _32));
    _19._m0._m5[2u] = uvec4(not(greaterThanEqual(_35, _37)));
    _19._m0._m4[3u].x = uint(!(_30 <= _32));
    _19._m0._m5[3u] = uvec4(not(lessThanEqual(_35, _37)));
    _19._m0._m4[4u].x = uint(!(_30 > _32));
    _19._m0._m5[4u] = uvec4(not(greaterThan(_35, _37)));
    _19._m0._m4[5u].x = uint(!(_30 < _32));
    _19._m0._m5[5u] = uvec4(not(lessThan(_35, _37)));
    _19._m0._m4[6u].x = uint((_30 < _32) || (_30 > _32));
    bvec4 _100 = lessThan(_35, _37);
    bvec4 _101 = greaterThan(_35, _37);
    _19._m0._m5[6u] = uvec4(bvec4(_100.x || _101.x, _100.y || _101.y, _100.z || _101.z, _100.w || _101.w));
}

void main()
{
    _23();
}

