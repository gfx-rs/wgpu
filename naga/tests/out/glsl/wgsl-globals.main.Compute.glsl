#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct FooStruct {
    vec3 v3_;
    float v1_;
};
struct mat3x2f32_std140_ {
    vec2 c_0_;
    vec2 c_1_;
    vec2 c_2_;
};
struct mat4x2f32_std140_ {
    vec2 c_0_;
    vec2 c_1_;
    vec2 c_2_;
    vec2 c_3_;
};
const bool Foo_1 = true;

shared float wg[10];

shared uint at_1;

layout(std430) buffer FooStruct_block_0Compute { FooStruct _group_0_binding_1_cs; };

layout(std430) readonly buffer type_6_block_1Compute { vec2 _group_0_binding_2_cs[]; };

layout(std140) uniform type_8_block_2Compute { vec4 _group_0_binding_3_cs[20]; };

layout(std140) uniform type_4_block_3Compute { vec3 _group_0_binding_4_cs; };

layout(std140) uniform mat3x2f32_std140_block_4Compute { mat3x2f32_std140_ _group_0_binding_5_cs; };

layout(std140) uniform type_12_block_5Compute { mat2x4 _group_0_binding_6_cs[2][2]; };

layout(std140) uniform type_16_block_6Compute { mat4x2f32_std140_ _group_0_binding_7_cs[2][2]; };


void main() {
    uint local_invocation_index = gl_LocalInvocationIndex;
    float Foo = 1.0;
    bool at = true;
    int idx = 0;
    vec3 arg = vec3(0.0);
    uint zero_init_index = 0u;
    zero_init_index = local_invocation_index;
    while(true) {
        uint _e2 = zero_init_index;
        if ((_e2 >= 10u)) {
            break;
        }
        wg[_e2] = 0.0;
        zero_init_index = (_e2 + 1u);
    }
    if ((local_invocation_index == 0u)) {
        at_1 = 0u;
    }
    memoryBarrierShared();
    barrier();
    idx = 1;
    arg = vec3(0.0);
    _group_0_binding_1_cs.v3_ = vec3(1.0);
    _group_0_binding_1_cs.v3_.x = 1.0;
    _group_0_binding_1_cs.v3_.x = 2.0;
    int _e24 = idx;
    _group_0_binding_1_cs.v3_[_e24] = 3.0;
    FooStruct _e27 = _group_0_binding_1_cs;
    arg = _e27.v3_;
    vec2 _e35 = _group_0_binding_7_cs[0][0].c_0_;
    vec2 _e37 = _group_0_binding_7_cs[0][0].c_1_;
    vec2 _e39 = _group_0_binding_7_cs[0][0].c_2_;
    vec2 _e41 = _group_0_binding_7_cs[0][0].c_3_;
    vec4 _e47 = _group_0_binding_6_cs[0][0][0];
    wg[7] = (mat4x2(_e35, _e37, _e39, _e41) * _e47).x;
    vec2 _e54 = _group_0_binding_5_cs.c_0_;
    vec2 _e56 = _group_0_binding_5_cs.c_1_;
    vec2 _e58 = _group_0_binding_5_cs.c_2_;
    vec3 _e61 = _group_0_binding_4_cs;
    wg[6] = (mat3x2(_e54, _e56, _e58) * _e61).x;
    float _e69 = _group_0_binding_2_cs[1].y;
    wg[5] = _e69;
    float _e75 = _group_0_binding_3_cs[0].w;
    wg[4] = _e75;
    float _e80 = _group_0_binding_1_cs.v1_;
    wg[3] = _e80;
    float _e86 = _group_0_binding_1_cs.v3_.x;
    wg[2] = _e86;
    _group_0_binding_1_cs.v1_ = 4.0;
    wg[1] = float(uint(_group_0_binding_2_cs.length()));
    atomicExchange(at_1, 2u);
    return;
}

