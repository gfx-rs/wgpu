#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;


void main() {
    vec2 local = vec2(0.0);
    int local_1 = 0;
    uint local_2 = 0u;
    local = (vec2(2.0, 2.0) * vec2(0.5, 0.5) + vec2(0.5, 0.5));
    vec2 a = local;
    local_1 = 32;
    int b = local_1;
    uint _e16 = (bitfieldExtract((3u), 0, 8) * bitfieldExtract((4u), 0, 8) + bitfieldExtract((3u), 8, 8) * bitfieldExtract((4u), 8, 8) + bitfieldExtract((3u), 16, 8) * bitfieldExtract((4u), 16, 8) + bitfieldExtract((3u), 24, 8) * bitfieldExtract((4u), 24, 8));
    uint _e18 = (7u + _e16);
    uint _e20 = (8u + _e16);
    local_2 = (bitfieldExtract((_e18), 0, 8) * bitfieldExtract((_e20), 0, 8) + bitfieldExtract((_e18), 8, 8) * bitfieldExtract((_e20), 8, 8) + bitfieldExtract((_e18), 16, 8) * bitfieldExtract((_e20), 16, 8) + bitfieldExtract((_e18), 24, 8) * bitfieldExtract((_e20), 24, 8));
    uint c = local_2;
    return;
}

