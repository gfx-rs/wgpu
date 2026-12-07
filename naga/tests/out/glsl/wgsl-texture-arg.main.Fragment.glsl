#version 310 es

precision highp float;
precision highp int;

uniform highp sampler2D _group_0_binding_0_fs;

layout(location = 0) out vec4 _fs2p_location0;

void main() {
    vec4 local = vec4(0.0);
    vec4 _e5 = texture(_group_0_binding_0_fs, vec2(vec2(0.0, 0.0)));
    local = _e5;
    vec4 _e7 = local;
    _fs2p_location0 = _e7;
    return;
}

