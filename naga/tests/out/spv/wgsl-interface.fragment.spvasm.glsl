#version 460

struct _5
{
    vec4 _m0;
    float _m1;
};

struct _7
{
    float _m0;
    uint _m1;
    float _m2;
};

struct _12
{
    uint _m0;
};

struct _13
{
    uint _m0;
};

layout(location = 1) in float _19;
layout(location = 0) out float _34;

void main()
{
    _7 _46 = _7(_5(gl_FragCoord, _19)._m1, uint(gl_SampleMaskIn) & (1u << (uint(gl_SampleID) & 31u)), float(gl_FrontFacing));
    gl_FragDepth = _46._m0;
    gl_FragDepth = clamp(gl_FragDepth, 0.0, 1.0);
    uint _50 = _46._m1;
    for (int i = 0; i < int(_0); i++)
    {
        gl_SampleMask[i] = int(_50[i]);
    }
    _34 = _46._m2;
}

