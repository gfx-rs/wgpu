#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(std430) buffer type_1_block_0Compute { uint _group_0_binding_0_cs[16]; };


void main() {
    uint u = _group_0_binding_0_cs[0];
    int i = int(u);
    int _e7_highp = findLSB(u);
    _group_0_binding_0_cs[1] = ((0u - uint(_e7_highp)) << 27u);
    int _e13_highp = findMSB(u);
    _group_0_binding_0_cs[2] = ~(uint(_e13_highp));
    int _e17_highp = bitCount(u);
    _group_0_binding_0_cs[3] = (uint(_e17_highp) << 16u);
    int _e22_highp = findLSB(u);
    _group_0_binding_0_cs[4] = (min(uint(_e22_highp), 32u) << 16u);
    int _e27_highp = findMSB(u);
    _group_0_binding_0_cs[5] = (uint(31 - _e27_highp) << 16u);
    int _e32_highp = findLSB(i);
    _group_0_binding_0_cs[6] = uint((_e32_highp << 16u));
    int _e38_highp = findMSB(i);
    _group_0_binding_0_cs[7] = uint((_e38_highp << 16u));
    int _e44_highp = bitCount(i);
    _group_0_binding_0_cs[8] = uint((_e44_highp << 16u));
    int _e50_highp = findLSB(i);
    _group_0_binding_0_cs[9] = uint((int(min(uint(_e50_highp), 32u)) << 16u));
    int _e56_highp = findMSB(i);
    _group_0_binding_0_cs[10] = uint(((i < 0 ? 0 : 31 - _e56_highp) << 16u));
    ivec2 _e63_highp = findLSB(uvec2(u));
    _group_0_binding_0_cs[11] = (min(uvec2(_e63_highp), uvec2(32u)) << uvec2(16u)).y;
    ivec3 _e71_highp = findMSB(uvec3(u));
    _group_0_binding_0_cs[12] = (uvec3(ivec3(31) - _e71_highp) << uvec3(16u)).z;
    ivec4 _e79_highp = findLSB(uvec4(u));
    _group_0_binding_0_cs[13] = ~(uvec4(_e79_highp)).w;
    ivec3 _e85_highp = findLSB(ivec3(i));
    _group_0_binding_0_cs[14] = uint((ivec3(min(uvec3(_e85_highp), uvec3(32u))) << uvec3(16u)).z);
    ivec4 _e93 = ivec4(i);
    ivec4 _e94_highp = findMSB(_e93);
    _group_0_binding_0_cs[15] = uint((mix(ivec4(31) - _e94_highp, ivec4(0), lessThan(_e93, ivec4(0))) << uvec4(16u)).w);
    return;
}

