#version 330 core

void main() {
    int i = 0;
    ivec2 i2_ = ivec2(0);
    ivec3 i3_ = ivec3(0);
    ivec4 i4_ = ivec4(0);
    uint u = 0u;
    uvec2 u2_ = uvec2(0u);
    uvec3 u3_ = uvec3(0u);
    uvec4 u4_ = uvec4(0u);
    vec2 f2_ = vec2(0.0);
    vec4 f4_ = vec4(0.0);
    vec4 _e23 = f4_;
    u = uint((int(round(clamp(_e23[0], -1.0, 1.0) * 127.0)) & 0xFF) | (int(round(clamp(_e23[1], -1.0, 1.0) * 127.0)) & 0xFF) << 8 | (int(round(clamp(_e23[2], -1.0, 1.0) * 127.0)) & 0xFF) << 16 | (int(round(clamp(_e23[3], -1.0, 1.0) * 127.0)) & 0xFF) << 24);
    vec4 _e25 = f4_;
    u = (uint(round(clamp(_e25[0], 0.0, 1.0) * 255.0)) | uint(round(clamp(_e25[1], 0.0, 1.0) * 255.0)) << 8 | uint(round(clamp(_e25[2], 0.0, 1.0) * 255.0)) << 16 | uint(round(clamp(_e25[3], 0.0, 1.0) * 255.0)) << 24);
    ivec4 _e27 = i4_;
    u = uint((_e27[0] & 0xFF) | ((_e27[1] & 0xFF) << 8) | ((_e27[2] & 0xFF) << 16) | ((_e27[3] & 0xFF) << 24));
    uvec4 _e29 = u4_;
    u = (_e29[0] & 0xFFu) | ((_e29[1] & 0xFFu) << 8) | ((_e29[2] & 0xFFu) << 16) | ((_e29[3] & 0xFFu) << 24);
    uint _e31 = u;
    f4_ = (vec4(ivec4(_e31 << 24, _e31 << 16, _e31 << 8, _e31) >> 24) / 127.0);
    uint _e33 = u;
    f4_ = (vec4(_e33 & 0xFFu, _e33 >> 8 & 0xFFu, _e33 >> 16 & 0xFFu, _e33 >> 24) / 255.0);
    uint _e35 = u;
    f2_ = (vec2(ivec2(_e35 << 16, _e35) >> 16) / 32767.0);
    uint _e37 = u;
    f2_ = (vec2(_e37 & 0xFFFFu, _e37 >> 16) / 65535.0);
    return;
}

