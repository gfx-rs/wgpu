////////////////////////////////
// Entry point: "main" (comp) //
////////////////////////////////
#version 460
layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;

struct _6
{
    mat2x3 _m0;
};

struct _11
{
    mat4 _m0;
    _6 _m1;
    mat3x2 _m2;
};

layout(set = 0, binding = 0, std430) buffer _19_18
{
    vec4 _m0[];
} _18;

layout(push_constant, std430) uniform _16_15
{
    _11 _m0;
} _15;

layout(push_constant, std430) uniform _22_21
{
    mat3 _m0;
} _21;

vec4 _24(mat4 _25, uint _26)
{
    vec4 _39;
    switch (_26)
    {
        case 0u:
        {
            _39 = _25[0];
            break;
        }
        case 1u:
        {
            _39 = _25[1];
            break;
        }
        case 2u:
        {
            _39 = _25[2];
            break;
        }
        case 3u:
        {
            _39 = _25[3];
            break;
        }
        default:
        {
            _39 = vec4(0.0);
            break;
        }
    }
    return _39;
}

vec3 _40(mat2x3 _41, uint _42)
{
    vec3 _51;
    switch (_42)
    {
        case 0u:
        {
            _51 = _41[0];
            break;
        }
        case 1u:
        {
            _51 = _41[1];
            break;
        }
        default:
        {
            _51 = vec3(0.0);
            break;
        }
    }
    return _51;
}

vec2 _52(mat3x2 _53, uint _54)
{
    vec2 _65;
    switch (_54)
    {
        case 0u:
        {
            _65 = _53[0];
            break;
        }
        case 1u:
        {
            _65 = _53[1];
            break;
        }
        case 2u:
        {
            _65 = _53[2];
            break;
        }
        default:
        {
            _65 = vec2(0.0);
            break;
        }
    }
    return _65;
}

void main()
{
    float _97;
    if (gl_LocalInvocationIndex < 4u)
    {
        _97 = _15._m0._m0[1u][gl_LocalInvocationIndex];
    }
    else
    {
        _97 = 0.0;
    }
    float _109;
    if (gl_LocalInvocationIndex < 4u)
    {
        _109 = _24(_15._m0._m0, gl_LocalInvocationIndex)[gl_LocalInvocationIndex];
    }
    else
    {
        _109 = 0.0;
    }
    _18._m0[0u] = _15._m0._m0[1u] + _24(_15._m0._m0, gl_LocalInvocationIndex);
    _18._m0[1u] = vec4(_97, _24(_15._m0._m0, gl_LocalInvocationIndex).z, _109, 0.0);
    _18._m0[2u] = vec4(_40(_15._m0._m1._m0, uint(int(gl_LocalInvocationIndex))), 0.0);
    _18._m0[3u] = vec4(_52(_15._m0._m2, gl_LocalInvocationIndex), 0.0, 0.0);
}


///////////////////////////////////////
// Entry point: "bare_matrix" (frag) //
///////////////////////////////////////
#version 460

struct _6
{
    mat2x3 _m0;
};

struct _11
{
    mat4 _m0;
    _6 _m1;
    mat3x2 _m2;
};

layout(set = 0, binding = 0, std430) buffer _19_18
{
    vec4 _m0[];
} _18;

layout(push_constant, std430) uniform _16_15
{
    _11 _m0;
} _15;

layout(push_constant, std430) uniform _22_21
{
    mat3 _m0;
} _21;

layout(location = 0) flat in uint _149;
layout(location = 0) out vec4 _151;

vec3 _135(mat3 _136, uint _137)
{
    vec3 _147;
    switch (_137)
    {
        case 0u:
        {
            _147 = _136[0];
            break;
        }
        case 1u:
        {
            _147 = _136[1];
            break;
        }
        case 2u:
        {
            _147 = _136[2];
            break;
        }
        default:
        {
            _147 = vec3(0.0);
            break;
        }
    }
    return _147;
}

void main()
{
    float _167;
    if (_149 < 3u)
    {
        _167 = _135(_21._m0, _149)[_149];
    }
    else
    {
        _167 = 0.0;
    }
    _151 = vec4(_135(_21._m0, _149).xy, _167, 1.0);
}

