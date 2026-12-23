#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

vec4 _26()
{
    return ((((vec4(ivec4(int(true)) + ivec4(0)) + vec4(bvec4(true))) + vec4(0.5)) + vec4(0.100000001490116119384765625)) + vec4(intBitsToFloat(1))) + intBitsToFloat(ivec4(1));
}

ivec4 _48(ivec4 _49, ivec4 _50)
{
    bvec4 _54 = equal(_50, ivec4(0));
    bvec4 _59 = equal(_49, ivec4(int(0x80000000)));
    bvec4 _60 = equal(_50, ivec4(-1));
    bvec4 _61 = bvec4(_59.x && _60.x, _59.y && _60.y, _59.z && _60.z, _59.w && _60.w);
    ivec4 _64 = mix(_50, ivec4(1), bvec4(_54.x || _61.x, _54.y || _61.y, _54.z || _61.z, _54.w || _61.w));
    return _49 - ((_49 / _64) * _64);
}

vec4 _71(float _69, int _70)
{
    return (((vec2(2.0) + vec2(_69)) - vec2(4.0)) / vec2(8.0)).xyxy + vec4(_48(ivec4(_70), ivec4(2)));
}

vec2 _92()
{
    vec2 _97 = vec2(2.0);
    _97 += vec2(1.0);
    _97 -= vec2(3.0);
    _97 /= vec2(4.0);
    return _97;
}

vec3 _109(vec3 _108)
{
    return vec3(notEqual(_108, vec3(0.0)));
}

bool _118()
{
    return true;
}

bool _122()
{
    return false;
}

bool _125()
{
    return true;
}

bool _128()
{
    return false;
}

void _131()
{
    bool _148 = false;
    bool _142 = false;
    bool _152 = false;
    bool _146 = false;
    bool _139 = false;
    bool _150 = false;
    bool _144 = false;
    if (!true)
    {
        _139 = false;
    }
    else
    {
        _139 = true;
    }
    if (true)
    {
        _142 = false;
    }
    else
    {
        _142 = false;
    }
    if (!false)
    {
        _144 = false;
    }
    else
    {
        _144 = true;
    }
    if (!_118())
    {
        _146 = _122();
    }
    else
    {
        _146 = true;
    }
    if (_146)
    {
        if (!_125())
        {
            _150 = _128();
        }
        else
        {
            _150 = true;
        }
        _148 = _150;
    }
    else
    {
        _148 = false;
    }
    if (false)
    {
        _152 = _122();
    }
    else
    {
        _152 = true;
    }
}

int _199(int _200, int _201)
{
    return _200 / (((_201 == 0) || ((_200 == int(0x80000000)) && (_201 == (-1)))) ? 1 : _201);
}

uint _211(uint _212, uint _213)
{
    return _212 / ((_213 == 0u) ? 1u : _213);
}

ivec2 _222(ivec2 _223, ivec2 _224)
{
    bvec2 _228 = equal(_224, ivec2(0));
    bvec2 _231 = equal(_223, ivec2(int(0x80000000)));
    bvec2 _232 = equal(_224, ivec2(-1));
    bvec2 _233 = bvec2(_231.x && _232.x, _231.y && _232.y);
    return _223 / mix(_224, ivec2(1), bvec2(_228.x || _233.x, _228.y || _233.y));
}

uvec3 _238(uvec3 _239, uvec3 _240)
{
    return _239 / mix(_240, uvec3(1u), equal(_240, uvec3(0u)));
}

int _248(int _249, int _250)
{
    int _257 = ((_250 == 0) || ((_249 == int(0x80000000)) && (_250 == (-1)))) ? 1 : _250;
    return _249 - ((_249 / _257) * _257);
}

uint _261(uint _262, uint _263)
{
    return _262 % ((_263 == 0u) ? 1u : _263);
}

ivec2 _268(ivec2 _269, ivec2 _270)
{
    bvec2 _272 = equal(_270, ivec2(0));
    bvec2 _273 = equal(_269, ivec2(int(0x80000000)));
    bvec2 _274 = equal(_270, ivec2(-1));
    bvec2 _275 = bvec2(_273.x && _274.x, _273.y && _274.y);
    ivec2 _277 = mix(_270, ivec2(1), bvec2(_272.x || _275.x, _272.y || _275.y));
    return _269 - ((_269 / _277) * _277);
}

uvec3 _281(uvec3 _282, uvec3 _283)
{
    return _282 % mix(_283, uvec3(1u), equal(_283, uvec3(0u)));
}

uvec2 _289(uvec2 _290, uvec2 _291)
{
    return _290 / mix(_291, uvec2(1u), equal(_291, uvec2(0u)));
}

uvec2 _299(uvec2 _300, uvec2 _301)
{
    return _300 % mix(_301, uvec2(1u), equal(_301, uvec2(0u)));
}

void _307()
{
    int _319 = 0;
    int _322 = 0;
    float _325 = -1.0;
    ivec2 _326 = -ivec2(1);
    vec2 _327 = -vec2(1.0);
    int _328 = 2 + 1;
    uint _329 = 2u + 1u;
    float _330 = 2.0 + 1.0;
    ivec2 _331 = ivec2(2) + ivec2(1);
    uvec3 _332 = uvec3(2u) + uvec3(1u);
    vec4 _333 = vec4(2.0) + vec4(1.0);
    int _334 = 2 - 1;
    uint _335 = 2u - 1u;
    float _336 = 2.0 - 1.0;
    ivec2 _337 = ivec2(2) - ivec2(1);
    uvec3 _338 = uvec3(2u) - uvec3(1u);
    vec4 _339 = vec4(2.0) - vec4(1.0);
    int _340 = 2 * 1;
    uint _341 = 2u * 1u;
    float _342 = 2.0 * 1.0;
    ivec2 _343 = ivec2(2) * ivec2(1);
    uvec3 _344 = uvec3(2u) * uvec3(1u);
    vec4 _345 = vec4(2.0) * vec4(1.0);
    float _348 = 2.0 / 1.0;
    vec4 _351 = vec4(2.0) / vec4(1.0);
    float _354 = 2.0 - 1.0 * trunc(2.0 / 1.0);
    vec4 _357 = vec4(2.0) - vec4(1.0) * trunc(vec4(2.0) / vec4(1.0));
    ivec2 _360 = ivec2(2) + ivec2(1);
    ivec2 _361 = ivec2(2) + ivec2(1);
    uvec2 _362 = uvec2(2u) + uvec2(1u);
    uvec2 _363 = uvec2(2u) + uvec2(1u);
    vec2 _364 = vec2(2.0) + vec2(1.0);
    vec2 _365 = vec2(2.0) + vec2(1.0);
    ivec2 _366 = ivec2(2) - ivec2(1);
    ivec2 _367 = ivec2(2) - ivec2(1);
    uvec2 _368 = uvec2(2u) - uvec2(1u);
    uvec2 _369 = uvec2(2u) - uvec2(1u);
    vec2 _370 = vec2(2.0) - vec2(1.0);
    vec2 _371 = vec2(2.0) - vec2(1.0);
    vec2 _380 = vec2(2.0) * 1.0;
    vec2 _381 = vec2(1.0) * 2.0;
    vec2 _386 = vec2(2.0) / vec2(1.0);
    vec2 _387 = vec2(2.0) / vec2(1.0);
    vec2 _392 = vec2(2.0) - vec2(1.0) * trunc(vec2(2.0) / vec2(1.0));
    vec2 _393 = vec2(2.0) - vec2(1.0) * trunc(vec2(2.0) / vec2(1.0));
    mat3 _394 = mat3(vec3(0.0), vec3(0.0), vec3(0.0)) * 1.0;
    mat3 _395 = mat3(vec3(0.0), vec3(0.0), vec3(0.0)) * 2.0;
    vec3 _396 = mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)) * vec4(1.0);
    vec4 _397 = vec3(2.0) * mat4x3(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0));
    _322 = _319 + int(0x80000000);
}

void _401()
{
    int _403 = ~1;
    uint _404 = ~1u;
    ivec2 _405 = ~ivec2(1);
    uvec3 _406 = ~uvec3(1u);
    int _407 = 2 | 1;
    uint _408 = 2u | 1u;
    ivec2 _409 = ivec2(2) | ivec2(1);
    uvec3 _410 = uvec3(2u) | uvec3(1u);
    int _411 = 2 & 1;
    uint _412 = 2u & 1u;
    ivec2 _413 = ivec2(2) & ivec2(1);
    uvec3 _414 = uvec3(2u) & uvec3(1u);
    int _415 = 2 ^ 1;
    uint _416 = 2u ^ 1u;
    ivec2 _417 = ivec2(2) ^ ivec2(1);
    uvec3 _418 = uvec3(2u) ^ uvec3(1u);
    int _419 = 2 << int(1u);
    uint _420 = 2u << 1u;
    ivec2 _421 = ivec2(2) << ivec2(uvec2(1u));
    uvec3 _422 = uvec3(2u) << uvec3(1u);
    int _423 = 2 >> int(1u);
    uint _424 = 2u >> 1u;
    ivec2 _425 = ivec2(2) >> ivec2(uvec2(1u));
    uvec3 _426 = uvec3(2u) >> uvec3(1u);
}

void _428()
{
}

void _467()
{
    int _469 = 0;
    ivec3 _471 = ivec3(0);
    _469 = 1;
    _469++;
    _469--;
    _469 *= _469;
    _469 = _199(_469, _469);
    _469 = _248(_469, 1);
    _469 &= 0;
    _469 |= 0;
    _469 ^= 0;
    _469 = _469 << int(2u);
    _469 = _469 >> int(1u);
    _469++;
    _469--;
    _471.y++;
    _471.y--;
}

void _509()
{
    int _511 = -1;
    int _512 = -1;
    int _514 = -1;
    int _516 = -1;
    int _518 = -1;
    int _521 = -1;
    int _525 = -1;
    int _530 = -1;
    float _535 = -1.0;
    float _536 = -1.0;
    float _538 = -1.0;
    float _540 = -1.0;
    float _542 = -1.0;
    float _545 = -1.0;
    float _549 = -1.0;
    float _554 = -1.0;
}

void main()
{
    _131();
    _307();
    _401();
    _428();
    _467();
    _509();
}

