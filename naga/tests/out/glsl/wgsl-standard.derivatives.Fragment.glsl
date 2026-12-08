#version 310 es

precision highp float;
precision highp int;

layout(location = 0) out vec4 _fs2p_location0;

void main() {
    vec4 foo = gl_FragCoord;
    vec4 x = vec4(0.0);
    vec4 y = vec4(0.0);
    vec4 z = vec4(0.0);
    bool local = false;
    vec4 _e1 = dFdx(foo);
    x = _e1;
    vec4 _e2 = dFdy(foo);
    y = _e2;
    vec4 _e3 = fwidth(foo);
    z = _e3;
    vec4 _e4 = dFdx(foo);
    x = _e4;
    vec4 _e5 = dFdy(foo);
    y = _e5;
    vec4 _e6 = fwidth(foo);
    z = _e6;
    vec4 _e7 = dFdx(foo);
    x = _e7;
    vec4 _e8 = dFdy(foo);
    y = _e8;
    vec4 _e9 = fwidth(foo);
    z = _e9;
    local = true;
    bool a = local;
    vec4 _e15 = x;
    vec4 _e16 = y;
    vec4 _e18 = z;
    _fs2p_location0 = ((_e15 + _e16) * _e18);
    return;
}

