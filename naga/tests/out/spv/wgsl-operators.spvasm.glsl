#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

ivec4 _23(ivec4 _25, ivec4 _26)
{
    bvec4 _31 = equal(_26, ivec4(0));
    bvec4 _36 = equal(_25, ivec4(int(0x80000000)));
    bvec4 _37 = equal(_26, ivec4(-1));
    bvec4 _38 = bvec4(_36.x && _37.x, _36.y && _37.y, _36.z && _37.z, _36.w && _37.w);
    ivec4 _41 = mix(_26, ivec4(1), bvec4(_31.x || _38.x, _31.y || _38.y, _31.z || _38.z, _31.w || _38.w));
    return _25 - ((_25 / _41) * _41);
}

int _45(int _47, int _48)
{
    return _47 / (((_48 == 0) || ((_47 == int(0x80000000)) && (_48 == (-1)))) ? 1 : _48);
}

int _57(int _58, int _59)
{
    int _66 = ((_59 == 0) || ((_58 == int(0x80000000)) && (_59 == (-1)))) ? 1 : _59;
    return _58 - ((_58 / _66) * _66);
}

void main()
{
    int _145 = 0;
    bool _139 = false;
    bool _133 = false;
    bool _127 = false;
    bool _121 = false;
    vec3 _114 = vec3(0.0);
    vec2 _106 = vec2(0.0);
    float _98 = 0.0;
    int _143 = 0;
    bool _137 = false;
    bool _131 = false;
    bool _125 = false;
    bool _119 = false;
    vec3 _111 = vec3(0.0);
    vec4 _104 = vec4(0.0);
    vec4 _95 = vec4(0.0);
    ivec3 _147 = ivec3(0);
    int _141 = 0;
    bool _135 = false;
    bool _129 = false;
    bool _123 = false;
    bool _116 = false;
    vec2 _109 = vec2(0.0);
    int _101 = 0;
    vec4 _154 = mix(vec4(0.0), vec4(1.0), vec4(0.5));
    _95 = ((((vec4(ivec4(int(true)) + ivec4(0)) + vec4(bvec4(true))) + _154) + mix(vec4(0.0), vec4(1.0), vec4(0.100000001490116119384765625))) + vec4(intBitsToFloat(1))) + intBitsToFloat(ivec4(1));
    _98 = float(gl_WorkGroupID.x);
    _101 = int(gl_WorkGroupID.y);
    _104 = (((vec2(2.0) + vec2(_98)) - vec2(4.0)) / vec2(8.0)).xyxy + vec4(_23(ivec4(_101), ivec4(2)));
    _106 = vec2(2.0);
    _106 += vec2(1.0);
    _106 -= vec2(3.0);
    _106 /= vec2(4.0);
    _109 = _106;
    _111 = vec3(1.0);
    _114 = vec3(notEqual(_111, vec3(0.0)));
    _116 = false;
    _119 = false;
    _121 = false;
    _123 = false;
    _125 = false;
    _127 = false;
    _129 = false;
    _131 = false;
    _133 = false;
    _135 = false;
    _137 = false;
    _139 = false;
    if (!true)
    {
        _116 = false;
    }
    else
    {
        _116 = true;
    }
    if (true)
    {
        _119 = false;
    }
    else
    {
        _119 = false;
    }
    if (!false)
    {
        _121 = false;
    }
    else
    {
        _121 = true;
    }
    _131 = true;
    if (!_131)
    {
        _133 = false;
        _123 = _133;
    }
    else
    {
        _123 = true;
    }
    if (_123)
    {
        _135 = true;
        if (!_135)
        {
            _137 = false;
            _127 = _137;
        }
        else
        {
            _127 = true;
        }
        _125 = _127;
    }
    else
    {
        _125 = false;
    }
    if (false)
    {
        _139 = false;
        _129 = _139;
    }
    else
    {
        _129 = true;
    }
    _141 = 0;
    _143 = 0;
    _143 = _141 + int(0x80000000);
    _145 = 0;
    _147 = ivec3(0);
    _145 = 1;
    _145++;
    _145--;
    _145 *= _145;
    _145 = _45(_145, _145);
    _145 = _57(_145, 1);
    _145 &= 0;
    _145 |= 0;
    _145 ^= 0;
    _145 = _145 << int(2u);
    _145 = _145 >> int(1u);
    _145++;
    _145--;
    _147.y++;
    _147.y--;
}

