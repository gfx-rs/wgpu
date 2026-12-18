#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;


void main() {
    uint packed_ = 12u;
    uint _e3 = packed_;
    int phony = ivec4(bitfieldExtract(int(_e3), 0, 8), bitfieldExtract(int(_e3), 8, 8), bitfieldExtract(int(_e3), 16, 8), bitfieldExtract(int(_e3), 24, 8))[2];
    uint _e6 = packed_;
    uint phony_1 = uvec4(bitfieldExtract(_e6, 0, 8), bitfieldExtract(_e6, 8, 8), bitfieldExtract(_e6, 16, 8), bitfieldExtract(_e6, 24, 8)).y;
    return;
}

