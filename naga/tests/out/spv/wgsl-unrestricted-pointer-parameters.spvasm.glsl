////////////////////////////////
// Entry point: "main" (comp) //
////////////////////////////////
#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _6
{
    uint _m0;
    uint _m1[4];
};

layout(set = 0, binding = 0, std430) buffer _22_21
{
    _6 _m0;
} _21;

layout(set = 0, binding = 1, std430) buffer _25_24
{
    uint _m0[];
} _24;

layout(set = 0, binding = 2, std430) readonly buffer _28_27
{
    float _m0[];
} _27;

layout(set = 0, binding = 3) uniform texture2D _30;
layout(set = 0, binding = 4) uniform sampler _32;

shared uint _34[64];
uint _36[4] = uint[](0u, 0u, 0u, 0u);

void main()
{
    uvec2 _107 = uvec2(4294967295u);
    uint _101 = 0u;
    uint _95 = 0u;
    uint _81 = 0u;
    uint _75 = 0u;
    uint _70 = 0u;
    uint _110 = 0u;
    uint _105 = 0u;
    uint _99 = 0u;
    bool _92 = false;
    uint _85 = 0u;
    uint _79 = 0u;
    uint _73 = 0u;
    uint _68[2] = uint[](0u, 0u);
    uvec2 _109 = uvec2(4294967295u);
    bool _103 = false;
    bool _97 = false;
    int _90 = 0;
    uint _83 = 0u;
    uint _77 = 0u;
    uint _72 = 3u;
    _110 = gl_LocalInvocationIndex;
    for (;;)
    {
        if (_110 >= 64u)
        {
            break;
        }
        _34[_110] = 0u;
        _110++;
        continue;
    }
    barrier();
    _73 = gl_LocalInvocationIndex;
    _21._m0._m0 = _73;
    _75 = 1u;
    _24._m0[gl_LocalInvocationIndex] = _75;
    _77 = 2u;
    uint _133 = _21._m0._m1[1u];
    _21._m0._m1[1u] = _133 + _77;
    _79 = _133;
    _81 = 3u;
    uint _139 = _21._m0._m1[2u];
    _21._m0._m1[2u] = _139 + _81;
    _83 = _139;
    _24._m0[0u] = _79 + _83;
    _85 = gl_LocalInvocationIndex;
    do
    {
        _92 = false;
        int _87 = 0;
        for (;;)
        {
            uvec2 _154 = _107;
            _107 = _154 - uvec2(uint(_154.y == 0u), 1u);
            if (all(equal(_154, uvec2(0u))))
            {
                break;
            }
            if (!(_87 < 64))
            {
                break;
            }
            if (_34[_87] == _85)
            {
                _90 = _87;
                _92 = true;
                break;
            }
            _87++;
            continue;
        }
        if (_92)
        {
            break;
        }
        _90 = -1;
        break;
    } while(false);
    _24._m0[1u] = uint(_90);
    do
    {
        _97 = false;
        switch (_24._m0[3u])
        {
            case 0u:
            {
                _95 = 10u;
                _97 = true;
                break;
            }
            case 1u:
            {
                _24._m0[3u] = 2u;
                break;
            }
            default:
            {
                _95 = 30u;
                _97 = true;
                break;
            }
        }
        if (_97)
        {
            break;
        }
        _95 = 20u;
        break;
    } while(false);
    _24._m0[2u] = _95;
    for (;;)
    {
        uvec2 _206 = _109;
        _109 = _206 - uvec2(uint(_206.y == 0u), 1u);
        if (all(equal(_206, uvec2(0u))))
        {
            break;
        }
        if (!(_70 < 2u))
        {
            break;
        }
        _99 = 0u;
        _101 = 0u;
        _99 = 1u;
        _68[_70] += _99;
        _99++;
        _101 = 1u;
        _68[_70] += _101;
        _101++;
        _70++;
        continue;
    }
    _36[1u] = 7u;
    _103 = gl_LocalInvocationIndex == 0u;
    do
    {
        if (_103)
        {
            break;
        }
        _24._m0[4u] = 5u;
        break;
    } while(false);
    _105 = _72;
    _24._m0[5u] = (_68[0u] + _36[1u]) + _105;
}


////////////////////////////////
// Entry point: "frag" (frag) //
////////////////////////////////
#version 460

struct _6
{
    uint _m0;
    uint _m1[4];
};

layout(set = 0, binding = 0, std430) buffer _22_21
{
    _6 _m0;
} _21;

layout(set = 0, binding = 1, std430) buffer _25_24
{
    uint _m0[];
} _24;

layout(set = 0, binding = 2, std430) readonly buffer _28_27
{
    float _m0[];
} _27;

layout(set = 0, binding = 3) uniform texture2D _30;
layout(set = 0, binding = 4) uniform sampler _32;

layout(location = 0) in vec2 _258;
layout(location = 0) out vec4 _261;
shared uint _34[64];
uint _36[4] = uint[](0u, 0u, 0u, 0u);

void main()
{
    float _271 = 0.0;
    uvec2 _276 = uvec2(4294967295u);
    bool _274 = false;
    do
    {
        _274 = false;
        uint _269 = 0u;
        for (;;)
        {
            uvec2 _286 = _276;
            _276 = _286 - uvec2(uint(_286.y == 0u), 1u);
            if (all(equal(_286, uvec2(0u))))
            {
                break;
            }
            if (!(_269 < uint(_27._m0.length())))
            {
                break;
            }
            if (_27._m0[_269] > 0.0)
            {
                _271 = _27._m0[_269];
                _274 = true;
                break;
            }
            _269++;
            continue;
        }
        if (_274)
        {
            break;
        }
        _271 = 0.0;
        break;
    } while(false);
    _261 = texture(sampler2D(_30, _32), _258) * _271;
}

