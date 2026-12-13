#version 460
#extension GL_EXT_ray_query : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _10
{
    uint _m0;
    uint _m1;
    float _m2;
    float _m3;
    vec3 _m4;
    vec3 _m5;
};

layout(set = 0, binding = 1, std430) buffer _14_13
{
    float _m0[2];
} _13;

layout(set = 0, binding = 0) uniform accelerationStructureEXT _11;

void _38(rayQueryEXT _39, accelerationStructureEXT _40, _10 _41, inout uint _42, out float _43)
{
    bool _70 = (_41._m0 & 256u) != 0u;
    bool _78 = (_41._m0 & 16u) != 0u;
    bool _81 = (_41._m0 & 32u) != 0u;
    bool _90 = (_41._m0 & 1u) != 0u;
    bool _92 = (_41._m0 & 2u) != 0u;
    bool _95 = (_41._m0 & 64u) != 0u;
    bool _98 = (_41._m0 & 128u) != 0u;
    _43 = _41._m3;
    if (((((((!((((((_92 && _90) || (_98 && _90)) || (_98 && _92)) || (_98 && _95)) || (_95 && _90)) || (_95 && _92))) && (_41._m2 <= _41._m3)) && (_41._m2 >= 0.0)) && (!(any(isnan(_41._m4)) || any(isinf(_41._m4))))) && (!(any(isnan(_41._m5)) || any(isinf(_41._m5))))) && (!(((_41._m0 & 512u) != 0u) && _70))) && (!(((_78 && _70) || (_81 && _70)) || (_81 && _78))))
    {
        rayQueryInitializeEXT(_39, _40, _41._m0, _41._m1, _41._m4, _41._m2, _41._m5, _41._m3);
        _42 = 1u;
    }
    else
    {
    }
}

float _122(rayQueryEXT _123, uint _124, float _125)
{
    float _128 = 0.0;
    if ((_124 & 1u) != 0u)
    {
        uint _134 = rayQueryGetIntersectionTypeEXT(_123, bool(1u));
        if (_134 == 0u)
        {
            _128 = _125;
        }
        else
        {
            float _140 = rayQueryGetIntersectionTEXT(_123, bool(1u));
            _128 = _140;
        }
    }
    return _128;
}

bool _167(rayQueryEXT _168, inout uint _169)
{
    bool _172 = false;
    if ((!((_169 & 4u) != 0u)) && ((_169 & 1u) != 0u))
    {
        bool _184 = rayQueryProceedEXT(_168);
        _172 = _184;
        _169 |= (_184 ? 2u : 6u);
    }
    return _172;
}

void _197(rayQueryEXT _198, uint _199, float _200, float _201)
{
    if ((!((_199 & 4u) != 0u)) && ((_199 & 2u) != 0u))
    {
        uint _215 = rayQueryGetIntersectionTypeEXT(_198, bool(0u));
        float _217 = rayQueryGetRayTMinEXT(_198);
        uint _218 = rayQueryGetIntersectionTypeEXT(_198, bool(1u));
        float _205;
        if (_218 == 0u)
        {
            _205 = _201;
        }
        else
        {
            float _224 = rayQueryGetIntersectionTEXT(_198, bool(1u));
            _205 = _224;
        }
        if (((_200 >= _217) && (_200 <= _205)) && (_215 == 1u))
        {
            rayQueryGenerateIntersectionEXT(_198, _200);
        }
    }
}

float _20(vec3 _17, vec3 _18, float _19)
{
    uint _32 = 0u;
    float _34 = 0.0;
    uvec2 _154 = uvec2(4294967295u);
    rayQueryEXT _29;
    _38(_29, _11, _10(0u, 255u, 0.100000001490116119384765625, 100.0, _17, _18), _32, _34);
    _13._m0[0u] = _122(_29, _32, _34);
    for (;;)
    {
        if (all(equal(uvec2(0u), _154)))
        {
            break;
        }
        _154 -= uvec2(uint(_154.y == 0u), 1u);
        bool _165 = _167(_29, _32);
        if (!_165)
        {
            break;
        }
        if (_19 <= _122(_29, _32, _34))
        {
            _197(_29, _32, _19, _34);
        }
        continue;
    }
    return _122(_29, _32, _34);
}

void main()
{
    float _244 = _20(vec3(0.0), vec3(0.0, 1.0, 0.0), 2.0);
    _13._m0[1u] = _244;
}

