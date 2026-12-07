// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

constant metal::float4 v_f32_one = metal::float4(1.0, 1.0, 1.0, 1.0);
constant metal::float4 v_f32_zero = metal::float4(0.0, 0.0, 0.0, 0.0);
constant metal::float4 v_f32_half = metal::float4(0.5, 0.5, 0.5, 0.5);
constant metal::int4 v_i32_one = metal::int4(1, 1, 1, 1);
constant bool b_false = false;
constant bool b_true = true;
constant bool short_circuit_1_invalid_rhs = false;
constant bool short_circuit_2_invalid_rhs = false;
constant bool short_circuit_3_ = true;
constant bool short_circuit_4_ = true;
metal::int4 naga_mod(metal::int4 lhs, metal::int4 rhs) {
    metal::int4 divisor = metal::select(rhs, 1, (lhs == (-2147483647 - 1) & rhs == -1) | (rhs == 0));
    return lhs - (lhs / divisor) * divisor;
}

int naga_div(int lhs, int rhs) {
    return lhs / metal::select(rhs, 1, (lhs == (-2147483647 - 1) & rhs == -1) | (rhs == 0));
}

int naga_mod(int lhs, int rhs) {
    int divisor = metal::select(rhs, 1, (lhs == (-2147483647 - 1) & rhs == -1) | (rhs == 0));
    return lhs - (lhs / divisor) * divisor;
}


struct main_Input {
};
kernel void main_(
  metal::uint3 id [[threadgroup_position_in_grid]]
) {
    metal::float4 local = {};
    float m = {};
    int n = {};
    metal::float4 local_1 = {};
    metal::float2 a = {};
    metal::float2 local_2 = {};
    metal::float3 x = {};
    metal::float3 local_3 = {};
    bool local_4 = {};
    bool local_5 = {};
    bool local_6 = {};
    bool local_7 = {};
    bool local_8 = {};
    bool local_9 = {};
    bool local_10 = {};
    bool local_11 = {};
    bool local_12 = {};
    bool local_13 = {};
    bool local_14 = {};
    bool local_15 = {};
    int prevent_const_eval = {};
    int wgpu_7437_ = {};
    int a_1 = {};
    metal::int3 vec0_ = {};
    local = ((((static_cast<metal::float4>(as_type<metal::int4>(as_type<metal::uint4>(metal::int4(true ? 1 : 0)) + as_type<metal::uint4>(metal::int4(0, 0, 0, 0)))) + (true ? v_f32_one : v_f32_zero)) + metal::mix(v_f32_zero, v_f32_one, v_f32_half)) + metal::mix(v_f32_zero, v_f32_one, 0.1)) + metal::float4(as_type<float>(1))) + as_type<metal::float4>(v_i32_one);
    m = static_cast<float>(id.x);
    float _e39 = m;
    n = static_cast<int>(id.y);
    int _e41 = n;
    local_1 = (((metal::float2(2.0) + metal::float2(_e39)) - metal::float2(4.0)) / metal::float2(8.0)).xyxy + static_cast<metal::float4>(naga_mod(metal::int4(_e41), metal::int4(2)));
    a = metal::float2(2.0);
    metal::float2 _e62 = a;
    a = _e62 + metal::float2(1.0);
    metal::float2 _e66 = a;
    a = _e66 - metal::float2(3.0);
    metal::float2 _e70 = a;
    a = _e70 / metal::float2(4.0);
    metal::float2 _e74 = a;
    local_2 = _e74;
    x = metal::float3(1.0, 1.0, 1.0);
    metal::float3 _e80 = x;
    local_3 = static_cast<metal::float3>(static_cast<metal::bool3>(_e80));
    local_4 = bool {};
    local_5 = bool {};
    local_6 = bool {};
    local_7 = bool {};
    local_8 = bool {};
    local_9 = bool {};
    local_10 = bool {};
    local_11 = bool {};
    local_12 = bool {};
    local_13 = bool {};
    local_14 = bool {};
    local_15 = bool {};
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
    prevent_const_eval = int {};
    wgpu_7437_ = int {};
    {
    }
    int _e104 = prevent_const_eval;
    wgpu_7437_ = as_type<int>(as_type<uint>(_e104) + as_type<uint>((-2147483647 - 1)));
    a_1 = int {};
    vec0_ = metal::int3 {};
    a_1 = 1;
    int _e109 = a_1;
    a_1 = as_type<int>(as_type<uint>(_e109) + as_type<uint>(1));
    int _e111 = a_1;
    a_1 = as_type<int>(as_type<uint>(_e111) - as_type<uint>(1));
    int _e113 = a_1;
    int _e114 = a_1;
    a_1 = as_type<int>(as_type<uint>(_e113) * as_type<uint>(_e114));
    int _e116 = a_1;
    int _e117 = a_1;
    a_1 = naga_div(_e116, _e117);
    int _e119 = a_1;
    a_1 = naga_mod(_e119, 1);
    int _e122 = a_1;
    a_1 = _e122 & 0;
    int _e124 = a_1;
    a_1 = _e124 | 0;
    int _e126 = a_1;
    a_1 = _e126 ^ 0;
    int _e129 = a_1;
    a_1 = _e129 << 2u;
    int _e132 = a_1;
    a_1 = _e132 >> 1u;
    int _e135 = a_1;
    a_1 = as_type<int>(as_type<uint>(_e135) + as_type<uint>(1));
    int _e138 = a_1;
    a_1 = as_type<int>(as_type<uint>(_e138) - as_type<uint>(1));
    int _e143 = vec0_[1];
    vec0_[1] = as_type<int>(as_type<uint>(_e143) + as_type<uint>(1));
    int _e147 = vec0_[1];
    vec0_[1] = as_type<int>(as_type<uint>(_e147) - as_type<uint>(1));
    return;
}
