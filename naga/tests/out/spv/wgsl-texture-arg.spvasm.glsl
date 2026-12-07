#version 460

layout(set = 0, binding = 0) uniform texture2D Texture;
layout(set = 0, binding = 1) uniform sampler Sampler;

layout(location = 0) out vec4 _14;

void main()
{
    vec4 _22 = vec4(0.0);
    _22 = texture(sampler2D(Texture, Sampler), vec2(0.0));
    _14 = _22;
}

