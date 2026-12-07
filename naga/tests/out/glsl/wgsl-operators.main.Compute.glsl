#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

const vec4 v_f32_one = vec4(1.0, 1.0, 1.0, 1.0);
const vec4 v_f32_zero = vec4(0.0, 0.0, 0.0, 0.0);
const vec4 v_f32_half = vec4(0.5, 0.5, 0.5, 0.5);
const ivec4 v_i32_one = ivec4(1, 1, 1, 1);
const bool b_false = false;
const bool b_true = true;
const bool short_circuit_1_invalid_rhs = false;
const bool short_circuit_2_invalid_rhs = false;
const bool short_circuit_3_ = true;
const bool short_circuit_4_ = true;


void main() {
    uvec3 id = gl_WorkGroupID;
    vec4 local = vec4(0.0);
    float m = 0.0;
    int n = 0;
    vec4 local_1 = vec4(0.0);
    vec2 a = vec2(0.0);
    vec2 local_2 = vec2(0.0);
    vec3 x = vec3(0.0);
    vec3 local_3 = vec3(0.0);
    bool local_4 = false;
    bool local_5 = false;
    bool local_6 = false;
    bool local_7 = false;
    bool local_8 = false;
    bool local_9 = false;
    bool local_10 = false;
    bool local_11 = false;
    bool local_12 = false;
    bool local_13 = false;
    bool local_14 = false;
    bool local_15 = false;
    int prevent_const_eval = 0;
    int wgpu_7437_ = 0;
    int a_1 = 0;
    ivec3 vec0_ = ivec3(0);
    local = (((((vec4((ivec4((true ? 1 : 0)) + ivec4(0, 0, 0, 0))) + (true ? v_f32_one : v_f32_zero)) + mix(v_f32_zero, v_f32_one, v_f32_half)) + mix(v_f32_zero, v_f32_one, 0.1)) + vec4(intBitsToFloat(1))) + intBitsToFloat(v_i32_one));
    m = float(id.x);
    float _e39 = m;
    n = int(id.y);
    int _e41 = n;
    ivec4 _e52 = ivec4(_e41);
    ivec4 _e54 = ivec4(2);
    local_1 = ((((vec2(2.0) + vec2(_e39)) - vec2(4.0)) / vec2(8.0)).xyxy + vec4((_e52 - _e54 * (_e52 / _e54))));
    a = vec2(2.0);
    vec2 _e62 = a;
    a = (_e62 + vec2(1.0));
    vec2 _e66 = a;
    a = (_e66 - vec2(3.0));
    vec2 _e70 = a;
    a = (_e70 / vec2(4.0));
    vec2 _e74 = a;
    local_2 = _e74;
    x = vec3(1.0, 1.0, 1.0);
    vec3 _e80 = x;
    local_3 = vec3(bvec3(_e80));
    local_4 = false;
    local_5 = false;
    local_6 = false;
    local_7 = false;
    local_8 = false;
    local_9 = false;
    local_10 = false;
    local_11 = false;
    local_12 = false;
    local_13 = false;
    local_14 = false;
    local_15 = false;
    if (!(true)) {
        local_4 = false;
    } else {
        local_4 = true;
    }
    if (true) {
        local_5 = false;
    } else {
        local_5 = false;
    }
    if (!(false)) {
        local_6 = false;
    } else {
        local_6 = true;
    }
    local_11 = true;
    bool _e88 = local_11;
    if (!(_e88)) {
        local_12 = false;
        bool _e91 = local_12;
        local_7 = _e91;
    } else {
        local_7 = true;
    }
    bool _e93 = local_7;
    if (_e93) {
        local_13 = true;
        bool _e95 = local_13;
        if (!(_e95)) {
            local_14 = false;
            bool _e98 = local_14;
            local_9 = _e98;
        } else {
            local_9 = true;
        }
        bool _e100 = local_9;
        local_8 = _e100;
    } else {
        local_8 = false;
    }
    if (false) {
        local_15 = false;
        bool _e102 = local_15;
        local_10 = _e102;
    } else {
        local_10 = true;
    }
    prevent_const_eval = 0;
    wgpu_7437_ = 0;
    {
    }
    int _e104 = prevent_const_eval;
    wgpu_7437_ = (_e104 + -2147483648);
    a_1 = 0;
    vec0_ = ivec3(0);
    a_1 = 1;
    int _e109 = a_1;
    a_1 = (_e109 + 1);
    int _e111 = a_1;
    a_1 = (_e111 - 1);
    int _e113 = a_1;
    int _e114 = a_1;
    a_1 = (_e113 * _e114);
    int _e116 = a_1;
    int _e117 = a_1;
    a_1 = (_e116 / _e117);
    int _e119 = a_1;
    a_1 = (_e119 - 1 * (_e119 / 1));
    int _e122 = a_1;
    a_1 = (_e122 & 0);
    int _e124 = a_1;
    a_1 = (_e124 | 0);
    int _e126 = a_1;
    a_1 = (_e126 ^ 0);
    int _e129 = a_1;
    a_1 = (_e129 << 2u);
    int _e132 = a_1;
    a_1 = (_e132 >> 1u);
    int _e135 = a_1;
    a_1 = (_e135 + 1);
    int _e138 = a_1;
    a_1 = (_e138 - 1);
    int _e143 = vec0_[1];
    vec0_[1] = (_e143 + 1);
    int _e147 = vec0_[1];
    vec0_[1] = (_e147 - 1);
    return;
}

