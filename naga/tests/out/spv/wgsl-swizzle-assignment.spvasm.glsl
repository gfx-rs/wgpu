#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer _19_18
{
    vec3 _m0[];
} _18;

uvec4 _15[1] = uvec4[](uvec4(0u));
shared mat2x4 _21;

void _152(inout uvec4 _151)
{
    _151 = uvec4(_151.x, 1u, 2u, _151.w);
    uvec4 _159 = _151;
    _151 = uvec4(_151.x, 100u, 99u, _151.w);
    _151.y = 50u;
    _151 = uvec4(_159.wyz.xy.x, _151.yz, _159.wyz.xy.y);
}

uint _24()
{
    _15[0u] += uvec4(2u, 4u, 8u, 10u);
    return 0u;
}

uvec2 _39()
{
    _15[0u].x = 900u;
    _15[0u].z = 100u;
    return uvec2(55u, 66u);
}

uvec4 _51()
{
    _15[0u] = uvec4(0u);
    uint _56 = _24();
    uvec2 _57 = _39();
    _15[_56] = uvec4(_57.yx, _15[_56].zw);
    uvec4 _67 = _15[0u];
    _15[0u] = uvec4(0u);
    uint _69 = _24();
    uvec4 _71 = _15[_69];
    uvec2 _73 = _39();
    _15[_69] = uvec4((_71.yx + _73).yx, _15[_69].zw);
    return _67 + _15[0u];
}

uvec4 _88(int _87)
{
    uvec4 _97 = uvec4(0u);
    _97 = uvec4(_97.x, 1u, 2u, _97.w);
    uvec4 _104 = _97;
    _97 = uvec4(1u, 2u, 3u, 4u);
    _97 = uvec4(4u, 3u, 2u, 1u);
    _97 = uvec4(_97.x, 100u, 99u, _97.w);
    _97.z = 99u;
    _97.z++;
    _97.y = 50u;
    switch (_87)
    {
        case 1:
        {
            _97.x = 7u;
            break;
        }
        default:
        {
            _97.w = 7u;
            break;
        }
    }
    switch (_87)
    {
        case 1:
        {
            _97.y = 8u;
            break;
        }
        default:
        {
            _97.x = 8u;
            break;
        }
    }
    uvec2 _130 = _97.xz * uvec2(3u);
    _97 = uvec4(_130.x, _97.y, _130.y, _97.w);
    uvec2 _140 = _97.yw << uvec2(1u, 2u);
    _97 = uvec4(_97.x, _140.x, _97.z, _140.y);
    return _97 + _104.wyz.xyzx;
}

void main()
{
    uvec4 _189 = uvec4(0u);
    if (gl_LocalInvocationIndex == 0u)
    {
        _21 = mat2x4(vec4(0.0), vec4(0.0));
    }
    barrier();
    _152(_189);
    _18._m0[gl_LocalInvocationIndex] = vec3(2.0, _18._m0[gl_LocalInvocationIndex].y, 1.0);
    _18._m0[gl_LocalInvocationIndex] = vec3(_18._m0[gl_LocalInvocationIndex].x, _18._m0[gl_LocalInvocationIndex].yz - vec2(1.0));
    _21[1u] = vec4(_21[1u].x, 4.0, _21[1u].z, 3.0);
    uvec4 _223 = _51();
    _18._m0[0u] = vec3(((_223 + _88(1)) + _189).xyz) + _21[1u].xyz;
}

