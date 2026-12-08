#version 460

struct _5
{
    float _m0;
    vec3 _m1;
};

const vec3 _24[12] = vec3[](vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0));

void main()
{
    uvec2 _44 = uvec2(4294967295u);
    vec3 _37 = vec3(0.0);
    _5 _39 = _5(0.0, vec3(0.0));
    vec3 _32 = vec3(0.0);
    vec3 _25[12] = vec3[](vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0));
    uvec2 _42 = uvec2(4294967295u);
    uint _35 = 0u;
    uint _27 = 0u;
    _25 = _24;
    _27 = 1u;
    _32 = vec3(0.0);
    _35 = 0u;
    _37 = vec3(0.0);
    vec3 _74[12];
    uint _30 = 0u;
    for (;;)
    {
        uvec2 _55 = _42;
        _42 = _55 - uvec2(uint(_55.y == 0u), 1u);
        if (all(equal(_55, uvec2(0u))))
        {
            break;
        }
        if (!(_30 < _27))
        {
            break;
        }
        _74 = _25;
        _32 = _74[_30];
        _30++;
        continue;
    }
    for (;;)
    {
        uvec2 _85 = _44;
        _44 = _85 - uvec2(uint(_85.y == 0u), 1u);
        if (all(equal(_85, uvec2(0u))))
        {
            break;
        }
        if (!(_35 < _27))
        {
            break;
        }
        _74 = _25;
        _37 = _74[_35];
        _35++;
        continue;
    }
    _39 = _5(0.0, vec3(0.0));
}

