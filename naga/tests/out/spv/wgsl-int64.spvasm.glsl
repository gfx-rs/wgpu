#version 460
#if defined(GL_ARB_gpu_shader_int64)
#extension GL_ARB_gpu_shader_int64 : require
#else
#error No extension available for 64-bit integers.
#endif
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _14
{
    uint _m0;
    int _m1;
    float _m2;
    uint64_t _m3;
    u64vec2 _m4;
    u64vec3 _m5;
    u64vec4 _m6;
    int64_t _m7;
    i64vec2 _m8;
    i64vec3 _m9;
    i64vec4 _m10;
    uint64_t _m11;
};

struct _18
{
    uint64_t _m0[2];
    int64_t _m1[2];
};

layout(set = 0, binding = 0, std140) uniform _24_23
{
    _14 _m0;
} _23;

layout(set = 0, binding = 1, std430) readonly buffer _27_26
{
    _14 _m0;
} _26;

layout(set = 0, binding = 2, std430) readonly buffer _30_29
{
    _18 _m0;
} _29;

layout(set = 0, binding = 3, std430) buffer _33_32
{
    _14 _m0;
} _32;

layout(set = 0, binding = 4, std430) buffer _36_35
{
    _18 _m0;
} _35;

int64_t _21 = 1l;

void main()
{
    int64_t _71 = 0l;
    uint64_t _64 = 0ul;
    int64_t _68 = 0l;
    uint64_t _61 = 0ul;
    int64_t _73 = 0l;
    uint64_t _66 = 0ul;
    _61 = 67ul;
    _64 = 20ul;
    _64 += ((31ul + 18446744073709551615ul) - 18446744073709551615ul);
    _64 += (_64 + 5ul);
    _64 += uint64_t(_23._m0._m0 + uint(_64));
    _64 += uint64_t(uint(_23._m0._m1 + int(_64)));
    _64 += uint64_t(clamp(_23._m0._m2 + float(_64), 0.0, 18446742974197923840.0));
    _64 += u64vec3(_23._m0._m3).z;
    _64 += uint64_t(_23._m0._m7);
    _64 += u64vec2(_23._m0._m8).y;
    _64 += u64vec3(_23._m0._m9).z;
    _64 += u64vec4(_23._m0._m10).w;
    _32._m0._m3 = _23._m0._m3 + _26._m0._m3;
    _32._m0._m4 = _23._m0._m4 + _26._m0._m4;
    _32._m0._m5 = _23._m0._m5 + _26._m0._m5;
    _32._m0._m6 = _23._m0._m6 + _26._m0._m6;
    _35._m0._m0 = _29._m0._m0;
    uint64_t _194 = _64;
    _64 += _194;
    _64 += min(max(_64, _64), _64);
    u64vec2 _205 = u64vec2(_64);
    u64vec2 _207 = u64vec2(_64);
    _64 += ((0ul + (_205.x * _207.x)) + (_205.y * _207.y));
    _64 += max(_64, _64);
    _64 += min(_64, _64);
    _66 = _64;
    _68 = 60l;
    _71 = 20l;
    _71 += ((31l - 1002003004005006l) + (-9223372036854775807l));
    _71 += (_71 + 5l);
    _71 += int64_t(int(_23._m0._m0 + uint(_71)));
    _71 += int64_t(_23._m0._m1 + int(_71));
    _71 += int64_t(clamp(_23._m0._m2 + float(_71), -9223372036854775808.0, 9223371487098961920.0));
    _71 += i64vec3(_23._m0._m7).z;
    _71 += int64_t(_23._m0._m3);
    _71 += i64vec2(_23._m0._m4).y;
    _71 += i64vec3(_23._m0._m5).z;
    _71 += i64vec4(_23._m0._m6).w;
    _71 += int64_t(0x8000000000000000ul);
    _32._m0._m7 = _23._m0._m7 + _26._m0._m7;
    _32._m0._m8 = _23._m0._m8 + _26._m0._m8;
    _32._m0._m9 = _23._m0._m9 + _26._m0._m9;
    _32._m0._m10 = _23._m0._m10 + _26._m0._m10;
    _35._m0._m1 = _29._m0._m1;
    _71 += abs(_71);
    _71 += min(max(_71, _71), _71);
    i64vec2 _341 = i64vec2(_71);
    i64vec2 _343 = i64vec2(_71);
    _71 += ((0l + (_341.x * _343.x)) + (_341.y * _343.y));
    _71 += max(_71, _71);
    _71 += min(_71, _71);
    _71 += sign(_71);
    _73 = _71;
    _32._m0._m11 = _66 + uint64_t(_73);
}

