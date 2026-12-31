#version 460
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform texture1D _16;
layout(set = 0, binding = 1) uniform texture2D _18;
layout(set = 0, binding = 2) uniform texture2DArray _20;
layout(set = 0, binding = 3) uniform texture3D _22;
layout(set = 0, binding = 4) uniform texture2DMS _24;
layout(set = 0, binding = 5) uniform texture2D _26;
layout(set = 0, binding = 6) uniform texture2DArray _28;

layout(location = 0) out vec4 _160;

vec4 _33(uint _31, uint _32)
{
    int _40 = int(min(_32, uint(textureQueryLevels(_16) - 1)));
    return texelFetch(_16, int(min(_31, (uint(textureSize(_16, _40)) - 1u))), _40);
}

vec4 _49(uvec2 _47, uint _48)
{
    int _55 = int(min(_48, uint(textureQueryLevels(_18) - 1)));
    return texelFetch(_18, ivec2(min(_47, (uvec2(textureSize(_18, _55)) - uvec2(1u)))), _55);
}

vec4 _65(uvec2 _62, uint _63, uint _64)
{
    int _72 = int(min(_64, uint(textureQueryLevels(_20) - 1)));
    return texelFetch(_20, ivec3(min(uvec3(_62, _63), (uvec3(textureSize(_20, _72)) - uvec3(1u)))), _72);
}

vec4 _82(uvec2 _79, int _80, uint _81)
{
    int _90 = int(min(_81, uint(textureQueryLevels(_20) - 1)));
    return texelFetch(_20, ivec3(min(uvec3(_79, uint(_80)), (uvec3(textureSize(_20, _90)) - uvec3(1u)))), _90);
}

vec4 _99(uvec3 _97, uint _98)
{
    int _105 = int(min(_98, uint(textureQueryLevels(_22) - 1)));
    return texelFetch(_22, ivec3(min(_97, (uvec3(textureSize(_22, _105)) - uvec3(1u)))), _105);
}

vec4 _114(uvec2 _112, uint _113)
{
    return texelFetch(_24, ivec2(min(_112, (uvec2(textureSize(_24)) - uvec2(1u)))), int(min(_113, uint(textureSamples(_24) - 1))));
}

float _128(uvec2 _126, uint _127)
{
    int _134 = int(min(_127, uint(textureQueryLevels(_26) - 1)));
    return texelFetch(_26, ivec2(min(_126, (uvec2(textureSize(_26, _134)) - uvec2(1u)))), _134).x;
}

float _145(uvec2 _142, uint _143, uint _144)
{
    int _152 = int(min(_144, uint(textureQueryLevels(_28) - 1)));
    return texelFetch(_28, ivec3(min(uvec3(_142, _143), (uvec3(textureSize(_28, _152)) - uvec3(1u)))), _152).x;
}

void main()
{
    _160 = vec4(0.0);
}

