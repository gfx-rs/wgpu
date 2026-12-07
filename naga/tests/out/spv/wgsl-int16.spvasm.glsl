#version 460
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_subgroup_extended_types_int16 : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct _14
{
    uint _m0;
    int _m1;
    float _m2;
    uint16_t _m3;
    u16vec2 _m4;
    u16vec3 _m5;
    u16vec4 _m6;
    int16_t _m7;
    i16vec2 _m8;
    i16vec3 _m9;
    i16vec4 _m10;
    uint16_t _m11;
};

struct _18
{
    uint16_t _m0[2];
    int16_t _m1[2];
};

layout(set = 0, binding = 0, std140) uniform _27_26
{
    _14 _m0;
} _26;

layout(set = 0, binding = 1, std430) readonly buffer _30_29
{
    _14 _m0;
} _29;

layout(set = 0, binding = 2, std430) readonly buffer _33_32
{
    _18 _m0;
} _32;

layout(set = 0, binding = 3, std430) buffer _36_35
{
    _14 _m0;
} _35;

layout(set = 0, binding = 4, std430) buffer _39_38
{
    _18 _m0;
} _38;

int16_t _24 = 1s;
shared uint16_t _41;

uint16_t _43(uint16_t _45, uint16_t _46)
{
    return _45 / ((_46 == 0us) ? 1us : _46);
}

uint16_t _54(uint16_t _55, uint16_t _56)
{
    return _55 % ((_56 == 0us) ? 1us : _56);
}

int16_t _61(int16_t _63, int16_t _64)
{
    return _63 / (((_64 == 0s) || ((_63 == (-32768s)) && (_64 == (-1s)))) ? 1s : _64);
}

int16_t _76(int16_t _77, int16_t _78)
{
    int16_t _85 = ((_78 == 0s) || ((_77 == (-32768s)) && (_78 == (-1s)))) ? 1s : _78;
    return _77 - ((_77 / _85) * _85);
}

void main()
{
    int16_t _138 = 0s;
    uint16_t _132 = 0us;
    int16_t _124 = 0s;
    int16_t _140[4] = int16_t[](0s, 0s, 0s, 0s);
    uint16_t _134 = 0us;
    uint16_t _127 = 0us;
    int16_t _143 = 0s;
    int16_t _136 = 0s;
    uint16_t _130 = 0us;
    if (gl_LocalInvocationIndex == 0u)
    {
        _41 = 0us;
    }
    barrier();
    _41 = 0us;
    _130 = 67us;
    _132 = 20us;
    _132 += 5us;
    _132 += uint16_t(_26._m0._m0);
    _132 += uint16_t(_26._m0._m1);
    _132 += u16vec3(_26._m0._m3).z;
    _35._m0._m3 = _26._m0._m3 + _29._m0._m3;
    _35._m0._m4 = _26._m0._m4 + _29._m0._m4;
    _35._m0._m5 = _26._m0._m5 + _29._m0._m5;
    _35._m0._m6 = _26._m0._m6 + _29._m0._m6;
    _38._m0._m0 = _32._m0._m0;
    uint16_t _210 = _132;
    _132 = _210;
    _132 = max(_132, _132);
    _132 = min(_132, _132);
    _132 = min(max(_132, _132), _132);
    _132 -= 1us;
    _132 *= 2us;
    _132 = _43(_132, 3us);
    _132 = _54(_132, 4us);
    _132 &= 255us;
    _132 |= 16us;
    _132 ^= 1us;
    _35._m0._m0 = uint(_132);
    _35._m0._m1 = int(int16_t(_132));
    _35._m0._m2 = float(_132);
    _132 = uint16_t(_35._m0._m0);
    _134 = _132;
    _136 = 60s;
    _138 = 20s;
    _140 = int16_t[](1s, 2s, 3s, 4s);
    _138 += 5s;
    _138 += int16_t(_26._m0._m0);
    _138 += int16_t(_26._m0._m1);
    _138 += i16vec3(_26._m0._m7).z;
    _35._m0._m7 = _26._m0._m7 + _29._m0._m7;
    _35._m0._m8 = _26._m0._m8 + _29._m0._m8;
    _35._m0._m9 = _26._m0._m9 + _29._m0._m9;
    _35._m0._m10 = _26._m0._m10 + _29._m0._m10;
    _38._m0._m1 = _32._m0._m1;
    _138 = abs(_138);
    _138 = max(_138, _138);
    _138 = min(_138, _138);
    _138 = min(max(_138, _138), _138);
    _138 = sign(_138);
    _138 -= 1s;
    _138 *= 2s;
    _138 = _61(_138, 3s);
    _138 = _76(_138, 4s);
    _138 &= 255s;
    _138 |= 16s;
    _138 ^= 1s;
    _138 = _138 << 2u;
    _138 = _138 >> 1u;
    _138 = -_138;
    _138 = (_138 < 0s) ? 2s : 1s;
    _140[0u] = _138;
    _138 = _140[1u];
    _138 = _140[1u];
    _35._m0._m0 = uint(uint16_t(_138));
    _35._m0._m1 = int(_138);
    _35._m0._m2 = float(_138);
    _138 = int16_t(_35._m0._m0);
    _138 = int16_t(uint16_t(_138));
    _35._m0._m8 = (_26._m0._m8 + _26._m0._m8) * i16vec2(2);
    _143 = _138;
    _35._m0._m11 = _134 + uint16_t(_143);
    _124 = int16_t(gl_SubgroupInvocationID);
    _124 = subgroupAdd(_124);
    _124 = subgroupMul(_124);
    _124 = subgroupMin(_124);
    _124 = subgroupMax(_124);
    _124 = subgroupExclusiveAdd(_124);
    _124 = subgroupInclusiveAdd(_124);
    _124 = subgroupBroadcastFirst(_124);
    _124 = subgroupShuffle(_124, 4u);
    _127 = uint16_t(gl_SubgroupInvocationID);
    _127 = subgroupAdd(_127);
    _127 = subgroupMin(_127);
    _127 = subgroupMax(_127);
    _35._m0._m7 = _124;
    _35._m0._m3 = _127;
}

