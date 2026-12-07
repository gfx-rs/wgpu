////////////////////////////////
// Entry point: "main" (comp) //
////////////////////////////////
#version 460
#extension GL_EXT_ray_query : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _10
{
    uint _m0;
    float _m1;
    uint _m2;
    uint _m3;
    uint _m4;
    uint _m5;
    uint _m6;
    vec2 _m7;
    bool _m8;
    mat4x3 _m9;
    mat4x3 _m10;
};

struct _12
{
    uint _m0;
    uint _m1;
    float _m2;
    float _m3;
    vec3 _m4;
    vec3 _m5;
};

struct _13
{
    uint _m0;
    vec3 _m1;
};

layout(set = 0, binding = 1, std430) buffer _19_18
{
    _13 _m0;
} _18;

layout(set = 0, binding = 0) uniform accelerationStructureEXT _16;

void _68(rayQueryEXT _69, accelerationStructureEXT _70, _12 _71, inout uint _72, out float _73)
{
    bool _98 = (_71._m0 & 256u) != 0u;
    bool _106 = (_71._m0 & 16u) != 0u;
    bool _109 = (_71._m0 & 32u) != 0u;
    bool _117 = (_71._m0 & 1u) != 0u;
    bool _120 = (_71._m0 & 2u) != 0u;
    bool _123 = (_71._m0 & 64u) != 0u;
    bool _126 = (_71._m0 & 128u) != 0u;
    _73 = _71._m3;
    if (((((((!((((((_120 && _117) || (_126 && _117)) || (_126 && _120)) || (_126 && _123)) || (_123 && _117)) || (_123 && _120))) && (_71._m2 <= _71._m3)) && (_71._m2 >= 0.0)) && (!(any(isnan(_71._m4)) || any(isinf(_71._m4))))) && (!(any(isnan(_71._m5)) || any(isinf(_71._m5))))) && (!(((_71._m0 & 512u) != 0u) && _98))) && (!(((_106 && _98) || (_109 && _98)) || (_109 && _106))))
    {
        rayQueryInitializeEXT(_69, _70, _71._m0, _71._m1, _71._m4, _71._m2, _71._m5, _71._m3);
        _72 = 1u;
    }
    else
    {
    }
}

bool _169(rayQueryEXT _170, inout uint _171)
{
    bool _173 = false;
    if ((!((_171 & 4u) != 0u)) && ((_171 & 1u) != 0u))
    {
        bool _184 = rayQueryProceedEXT(_170);
        _173 = _184;
        _171 |= (_184 ? 2u : 6u);
    }
    return _173;
}

_10 _196(rayQueryEXT _197, uint _198)
{
    _10 _201 = _10(0u, 0.0, 0u, 0u, 0u, 0u, 0u, vec2(0.0), false, mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)), mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)));
    if (((_198 & 4u) != 0u) && ((_198 & 2u) != 0u))
    {
        uint _210 = rayQueryGetIntersectionTypeEXT(_197, bool(1u));
        _201._m0 = _210;
        if (_210 != 0u)
        {
            uint _215 = rayQueryGetIntersectionInstanceCustomIndexEXT(_197, bool(1u));
            uint _216 = rayQueryGetIntersectionInstanceIdEXT(_197, bool(1u));
            uint _217 = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(_197, bool(1u));
            uint _218 = rayQueryGetIntersectionGeometryIndexEXT(_197, bool(1u));
            uint _219 = rayQueryGetIntersectionPrimitiveIndexEXT(_197, bool(1u));
            mat4x3 _220 = rayQueryGetIntersectionObjectToWorldEXT(_197, bool(1u));
            mat4x3 _221 = rayQueryGetIntersectionWorldToObjectEXT(_197, bool(1u));
            _201._m2 = _215;
            _201._m3 = _216;
            _201._m4 = _217;
            _201._m5 = _218;
            _201._m6 = _219;
            _201._m9 = _220;
            _201._m10 = _221;
            float _236 = rayQueryGetIntersectionTEXT(_197, bool(1u));
            _201._m1 = _236;
            if (_210 == 1u)
            {
                vec2 _238 = rayQueryGetIntersectionBarycentricsEXT(_197, bool(1u));
                bool _239 = rayQueryGetIntersectionFrontFaceEXT(_197, bool(1u));
                _201._m7 = _238;
                _201._m8 = _239;
            }
        }
    }
    return _201;
}

void main()
{
    vec3 _59 = vec3(0.0);
    _10 _52 = _10(0u, 0.0, 0u, 0u, 0u, 0u, 0u, vec2(0.0), false, mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)), mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)));
    vec3 _41 = vec3(0.0);
    uvec2 _61 = uvec2(4294967295u);
    vec3 _55 = vec3(0.0);
    vec3 _44 = vec3(0.0);
    _10 _57 = _10(0u, 0.0, 0u, 0u, 0u, 0u, 0u, vec2(0.0), false, mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)), mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)));
    uint _49 = 0u;
    float _51 = 0.0;
    _41 = vec3(0.0);
    _44 = vec3(0.0, 1.0, 0.0);
    rayQueryEXT _46;
    _68(_46, _16, _12(4u, 255u, 0.100000001490116119384765625, 100.0, _41, _44), _49, _51);
    for (;;)
    {
        uvec2 _155 = _61;
        _61 = _155 - uvec2(uint(_155.y == 0u), 1u);
        if (all(equal(_155, uvec2(0u))))
        {
            break;
        }
        bool _166 = _169(_46, _49);
        if (!_166)
        {
            break;
        }
        continue;
    }
    _52 = _196(_46, _49);
    _18._m0._m0 = uint(_52._m0 == 0u);
    _55 = vec3(0.0, 1.0, 0.0) * _52._m1;
    _57 = _52;
    _59 = normalize(_55 - (_57._m9 * vec4(normalize((_57._m10 * vec4(_55, 1.0)).xy) * 2.400000095367431640625, 0.0, 1.0)));
    _18._m0._m1 = _59;
}


//////////////////////////////////////////
// Entry point: "main_candidate" (comp) //
//////////////////////////////////////////
#version 460
#extension GL_EXT_ray_query : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _10
{
    uint _m0;
    float _m1;
    uint _m2;
    uint _m3;
    uint _m4;
    uint _m5;
    uint _m6;
    vec2 _m7;
    bool _m8;
    mat4x3 _m9;
    mat4x3 _m10;
};

struct _12
{
    uint _m0;
    uint _m1;
    float _m2;
    float _m3;
    vec3 _m4;
    vec3 _m5;
};

struct _13
{
    uint _m0;
    vec3 _m1;
};

layout(set = 0, binding = 0) uniform accelerationStructureEXT _16;

void _68(rayQueryEXT _69, accelerationStructureEXT _70, _12 _71, inout uint _72, out float _73)
{
    bool _98 = (_71._m0 & 256u) != 0u;
    bool _106 = (_71._m0 & 16u) != 0u;
    bool _109 = (_71._m0 & 32u) != 0u;
    bool _117 = (_71._m0 & 1u) != 0u;
    bool _120 = (_71._m0 & 2u) != 0u;
    bool _123 = (_71._m0 & 64u) != 0u;
    bool _126 = (_71._m0 & 128u) != 0u;
    _73 = _71._m3;
    if (((((((!((((((_120 && _117) || (_126 && _117)) || (_126 && _120)) || (_126 && _123)) || (_123 && _117)) || (_123 && _120))) && (_71._m2 <= _71._m3)) && (_71._m2 >= 0.0)) && (!(any(isnan(_71._m4)) || any(isinf(_71._m4))))) && (!(any(isnan(_71._m5)) || any(isinf(_71._m5))))) && (!(((_71._m0 & 512u) != 0u) && _98))) && (!(((_106 && _98) || (_109 && _98)) || (_109 && _106))))
    {
        rayQueryInitializeEXT(_69, _70, _71._m0, _71._m1, _71._m4, _71._m2, _71._m5, _71._m3);
        _72 = 1u;
    }
    else
    {
    }
}

_10 _280(rayQueryEXT _281, uint _282)
{
    _10 _284 = _10(0u, 0.0, 0u, 0u, 0u, 0u, 0u, vec2(0.0), false, mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)), mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)));
    if ((!((_282 & 4u) != 0u)) && ((_282 & 2u) != 0u))
    {
        uint _294 = rayQueryGetIntersectionTypeEXT(_281, bool(0u));
        uint _296 = (_294 == 0u) ? 1u : 3u;
        _284._m0 = _296;
        if (_296 != 0u)
        {
            uint _301 = rayQueryGetIntersectionInstanceCustomIndexEXT(_281, bool(0u));
            uint _302 = rayQueryGetIntersectionInstanceIdEXT(_281, bool(0u));
            uint _303 = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(_281, bool(0u));
            uint _304 = rayQueryGetIntersectionGeometryIndexEXT(_281, bool(0u));
            uint _305 = rayQueryGetIntersectionPrimitiveIndexEXT(_281, bool(0u));
            mat4x3 _306 = rayQueryGetIntersectionObjectToWorldEXT(_281, bool(0u));
            mat4x3 _307 = rayQueryGetIntersectionWorldToObjectEXT(_281, bool(0u));
            _284._m2 = _301;
            _284._m3 = _302;
            _284._m4 = _303;
            _284._m5 = _304;
            _284._m6 = _305;
            _284._m9 = _306;
            _284._m10 = _307;
            if (_296 == 1u)
            {
                float _318 = rayQueryGetIntersectionTEXT(_281, bool(0u));
                _284._m1 = _318;
                vec2 _320 = rayQueryGetIntersectionBarycentricsEXT(_281, bool(0u));
                bool _321 = rayQueryGetIntersectionFrontFaceEXT(_281, bool(0u));
                _284._m7 = _320;
                _284._m8 = _321;
            }
        }
    }
    return _284;
}

void _332(rayQueryEXT _333, uint _334, float _335, float _336)
{
    if ((!((_334 & 4u) != 0u)) && ((_334 & 2u) != 0u))
    {
        uint _349 = rayQueryGetIntersectionTypeEXT(_333, bool(0u));
        float _351 = rayQueryGetRayTMinEXT(_333);
        uint _352 = rayQueryGetIntersectionTypeEXT(_333, bool(1u));
        float _339;
        if (_352 == 0u)
        {
            _339 = _336;
        }
        else
        {
            float _358 = rayQueryGetIntersectionTEXT(_333, bool(1u));
            _339 = _358;
        }
        if (((_335 >= _351) && (_335 <= _339)) && (_349 == 1u))
        {
            rayQueryGenerateIntersectionEXT(_333, _335);
        }
    }
}

void _373(rayQueryEXT _374, uint _375)
{
    if ((!((_375 & 4u) != 0u)) && ((_375 & 2u) != 0u))
    {
        uint _386 = rayQueryGetIntersectionTypeEXT(_374, bool(0u));
        if (_386 == 0u)
        {
            rayQueryConfirmIntersectionEXT(_374);
        }
    }
}

void _392(rayQueryEXT _393, uint _394)
{
    if ((!((_394 & 4u) != 0u)) && ((_394 & 2u) != 0u))
    {
        rayQueryTerminateEXT(_393);
    }
}

void main()
{
    uint _276 = 0u;
    float _277 = 0.0;
    rayQueryEXT _275;
    _68(_275, _16, _12(4u, 255u, 0.100000001490116119384765625, 100.0, vec3(0.0), vec3(0.0, 1.0, 0.0)), _276, _277);
    _10 _325 = _280(_275, _276);
    if (_325._m0 == 3u)
    {
        _332(_275, _276, 10.0, _277);
        return;
    }
    else
    {
        if (_325._m0 == 1u)
        {
            _373(_275, _276);
            return;
        }
        else
        {
            _392(_275, _276);
            return;
        }
    }
}

