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

uint16_t _245(uint16_t _246, uint16_t _247)
{
    return _246 / ((_247 == 0us) ? 1us : _247);
}

uint16_t _254(uint16_t _255, uint16_t _256)
{
    return _255 % ((_256 == 0us) ? 1us : _256);
}

uint16_t _263(uint16_t _262)
{
    uint16_t _276 = 20us;
    _276 += 5us;
    _276 += uint16_t(_26._m0._m0);
    _276 += uint16_t(_26._m0._m1);
    _276 += u16vec3(_26._m0._m3).z;
    _35._m0._m3 = _26._m0._m3 + _29._m0._m3;
    _35._m0._m4 = _26._m0._m4 + _29._m0._m4;
    _35._m0._m5 = _26._m0._m5 + _29._m0._m5;
    _35._m0._m6 = _26._m0._m6 + _29._m0._m6;
    _38._m0._m0 = _32._m0._m0;
    uint16_t _337 = _276;
    _276 = _337;
    _276 = max(_276, _276);
    _276 = min(_276, _276);
    _276 = min(max(_276, _276), _276);
    _276 -= 1us;
    _276 *= 2us;
    _276 = _245(_276, 3us);
    _276 = _254(_276, 4us);
    _276 &= 255us;
    _276 |= 16us;
    _276 ^= 1us;
    _35._m0._m0 = uint(_276);
    _35._m0._m1 = int(int16_t(_276));
    _35._m0._m2 = float(_276);
    _276 = uint16_t(_35._m0._m0);
    return _276;
}

int16_t _43(int16_t _44, int16_t _45)
{
    return _44 / (((_45 == 0s) || ((_44 == (-32768s)) && (_45 == (-1s)))) ? 1s : _45);
}

int16_t _59(int16_t _60, int16_t _61)
{
    int16_t _68 = ((_61 == 0s) || ((_60 == (-32768s)) && (_61 == (-1s)))) ? 1s : _61;
    return _60 - ((_60 / _68) * _68);
}

int16_t _74(int16_t _73)
{
    int16_t _96 = 20s;
    int16_t _98[4] = int16_t[](1s, 2s, 3s, 4s);
    _96 += 5s;
    _96 += int16_t(_26._m0._m0);
    _96 += int16_t(_26._m0._m1);
    _96 += i16vec3(_26._m0._m7).z;
    _35._m0._m7 = _26._m0._m7 + _29._m0._m7;
    _35._m0._m8 = _26._m0._m8 + _29._m0._m8;
    _35._m0._m9 = _26._m0._m9 + _29._m0._m9;
    _35._m0._m10 = _26._m0._m10 + _29._m0._m10;
    _38._m0._m1 = _32._m0._m1;
    _96 = abs(_96);
    _96 = max(_96, _96);
    _96 = min(_96, _96);
    _96 = min(max(_96, _96), _96);
    _96 = sign(_96);
    _96 -= 1s;
    _96 *= 2s;
    _96 = _43(_96, 3s);
    _96 = _59(_96, 4s);
    _96 &= 255s;
    _96 |= 16s;
    _96 ^= 1s;
    uint _194 = 2u & 15u;
    _96 = _96 << _194;
    uint _197 = 1u & 15u;
    _96 = _96 >> _197;
    _96 = -_96;
    _96 = (_96 < 0s) ? 2s : 1s;
    _98[0u] = _96;
    _96 = _98[1u];
    _96 = _98[1u];
    _35._m0._m0 = uint(uint16_t(_96));
    _35._m0._m1 = int(_96);
    _35._m0._m2 = float(_96);
    _96 = int16_t(_35._m0._m0);
    _96 = int16_t(uint16_t(_96));
    _35._m0._m8 = (_26._m0._m8 + _26._m0._m8) * i16vec2(2);
    return _96;
}

void main()
{
    int16_t _389 = 0s;
    uint16_t _391 = 0us;
    if (gl_LocalInvocationIndex == 0u)
    {
        _41 = 0us;
    }
    barrier();
    _41 = 0us;
    uint16_t _402 = _263(67us);
    int16_t _403 = _74(60s);
    _35._m0._m11 = _402 + uint16_t(_403);
    _389 = int16_t(gl_SubgroupInvocationID);
    _389 = subgroupAdd(_389);
    _389 = subgroupMul(_389);
    _389 = subgroupMin(_389);
    _389 = subgroupMax(_389);
    _389 = subgroupExclusiveAdd(_389);
    _389 = subgroupInclusiveAdd(_389);
    _389 = subgroupBroadcastFirst(_389);
    _389 = subgroupShuffle(_389, 4u);
    _391 = uint16_t(gl_SubgroupInvocationID);
    _391 = subgroupAdd(_391);
    _391 = subgroupMin(_391);
    _391 = subgroupMax(_391);
    _35._m0._m7 = _389;
    _35._m0._m3 = _391;
}

