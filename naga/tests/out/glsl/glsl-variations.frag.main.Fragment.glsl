#version 310 es

precision highp float;
precision highp int;

uniform highp samplerCube _group_0_binding_0_fs;


void main() {
    ivec2 sizeCube = ivec2(0);
    float a = 0.0;
    sizeCube = ivec2(0);
    a = 1.0;
    sizeCube = ivec2(uvec2(textureSize(_group_0_binding_0_fs, 0).xy));
    return;
}

