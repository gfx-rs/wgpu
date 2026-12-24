///////////////////////////////////
// Entry point: "compute" (comp) //
///////////////////////////////////
#version 460
#extension GL_ARB_shader_clock : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer _7_6
{
    uint _m0[];
} _6;

uint _12(uvec2 _10, uvec2 _11)
{
    return _11.x - _10.x;
}

void main()
{
    uvec2 _26 = clock2x32ARB();
    _6._m0[0u] = _6._m0[1u] * 3u;
    uvec2 _33 = clock2x32ARB();
    _6._m0[2u] = _12(_26, _33);
}


//////////////////////////////////
// Entry point: "nested" (comp) //
//////////////////////////////////
#version 460
#extension GL_ARB_shader_clock : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer _7_6
{
    uint _m0[];
} _6;

void main()
{
    if (gl_LocalInvocationIndex == 0u)
    {
        uvec2 _49 = clock2x32ARB();
        _6._m0[0u] = _49.y;
        return;
    }
    else
    {
        return;
    }
}


////////////////////////////////////
// Entry point: "fragment" (frag) //
////////////////////////////////////
#version 460
#extension GL_ARB_shader_clock : require

layout(set = 0, binding = 0, std430) buffer _7_6
{
    uint _m0[];
} _6;

layout(location = 0) out uvec2 _53;

void main()
{
    uvec2 _57 = clock2x32ARB();
    uvec2 _58 = clock2x32ARB();
    _53 = _58;
}

