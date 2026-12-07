#version 320 es

precision highp float;
precision highp int;


void main() {
    vec2 local = vec2(0.0);
    local = fma(vec2(2.0, 2.0), vec2(0.5, 0.5), vec2(0.5, 0.5));
    vec2 a = local;
    return;
}

