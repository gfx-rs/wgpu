#version 460

layout(set = 0, binding = 0, std140) uniform _10_9
{
    mat4 _m0;
} _9;

layout(location = 0) in vec3 _100;
layout(location = 0) out vec4 _103;

vec4 _16(mat4 _13, mat3 _14, vec3 _15)
{
    return _13 * vec4(_14 * _15, 1.0);
}

vec4 _33(mat4 _24, mat3 _28, vec3 _32)
{
    vec4 _37 = vec4(0.0);
    int _40 = 0;
    uvec2 _58 = uvec2(4294967295u);
    mat4 _26 = _24;
    mat3 _30 = _28;
    _37 = _24[1];
    for (;;)
    {
        if (all(equal(uvec2(0u), _58)))
        {
            break;
        }
        _58 -= uvec2(uint(_58.y == 0u), 1u);
        if (!(_40 < 4))
        {
            break;
        }
        _37 += _16(_26, _30, _32 * float(_40));
        _40++;
        continue;
    }
    return _37;
}

vec4 _87(mat4 _85, vec3 _86)
{
    return _16(transpose(_85), mat3(_85[0].xyz, _85[1].xyz, _85[2].xyz), _86);
}

void main()
{
    _103 = _33(_9._m0, mat3(_9._m0[0u].xyz, _9._m0[1u].xyz, _9._m0[2u].xyz), _100) + _87(_9._m0, _100);
}

