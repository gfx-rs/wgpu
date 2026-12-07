// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct UniformCompatible {
    uint val_u32_;
    int val_i32_;
    float val_f32_;
    half val_f16_;
    char _pad4[2];
    metal::half2 val_f16_2_;
    char _pad5[4];
    metal::half3 val_f16_3_;
    metal::half4 val_f16_4_;
    half final_value;
    char _pad8[2];
    metal::half2x2 val_mat2x2_;
    char _pad9[4];
    metal::half2x3 val_mat2x3_;
    metal::half2x4 val_mat2x4_;
    metal::half3x2 val_mat3x2_;
    char _pad12[4];
    metal::half3x3 val_mat3x3_;
    metal::half3x4 val_mat3x4_;
    metal::half4x2 val_mat4x2_;
    metal::half4x3 val_mat4x3_;
    metal::half4x4 val_mat4x4_;
};
struct type_16 {
    half inner[2];
};
struct StorageCompatible {
    type_16 val_f16_array_2_;
};
struct LayoutTest {
    half scalar1_;
    half scalar2_;
    char _pad2[4];
    metal::packed_half3 v3_;
    half tuck_in;
    half scalar4_;
    char _pad5[2];
    uint larger;
};
constant half constant_variable = 15.203125h;

kernel void main_(
  constant UniformCompatible& input_uniform [[user(fake0)]]
, device UniformCompatible const& input_storage [[user(fake0)]]
, device StorageCompatible const& input_arrays [[user(fake0)]]
, device UniformCompatible& output [[user(fake0)]]
, device StorageCompatible& output_arrays [[user(fake0)]]
) {
    half x = {};
    LayoutTest l = {};
    half val = {};
    half local = {};
    x = 2.0h;
    l = LayoutTest {};
    val = 15.203125h;
    half _e3 = val;
    val = _e3 + -33344.0h;
    half _e6 = val;
    half _e7 = val;
    val = _e6 + (_e7 + 5.0h);
    half _e11 = val;
    float _e14 = input_uniform.val_f32_;
    half _e15 = val;
    val = _e11 + static_cast<half>(_e14 + static_cast<float>(_e15));
    half _e20 = val;
    half _e23 = input_uniform.val_f16_;
    val = _e20 + metal::half3(_e23).z;
    output.val_i32_ = 65504;
    output.val_i32_ = -65504;
    output.val_u32_ = 65504u;
    output.val_u32_ = 0u;
    output.val_f32_ = 65504.0;
    output.val_f32_ = -65504.0;
    half _e43 = input_uniform.val_f16_;
    half _e46 = input_storage.val_f16_;
    output.val_f16_ = _e43 + _e46;
    metal::half2 _e52 = input_uniform.val_f16_2_;
    metal::half2 _e55 = input_storage.val_f16_2_;
    output.val_f16_2_ = _e52 + _e55;
    metal::half3 _e61 = input_uniform.val_f16_3_;
    metal::half3 _e64 = input_storage.val_f16_3_;
    output.val_f16_3_ = _e61 + _e64;
    metal::half4 _e70 = input_uniform.val_f16_4_;
    metal::half4 _e73 = input_storage.val_f16_4_;
    output.val_f16_4_ = _e70 + _e73;
    metal::half2x2 _e79 = input_uniform.val_mat2x2_;
    metal::half2x2 _e82 = input_storage.val_mat2x2_;
    output.val_mat2x2_ = _e79 + _e82;
    metal::half2x3 _e88 = input_uniform.val_mat2x3_;
    metal::half2x3 _e91 = input_storage.val_mat2x3_;
    output.val_mat2x3_ = _e88 + _e91;
    metal::half2x4 _e97 = input_uniform.val_mat2x4_;
    metal::half2x4 _e100 = input_storage.val_mat2x4_;
    output.val_mat2x4_ = _e97 + _e100;
    metal::half3x2 _e106 = input_uniform.val_mat3x2_;
    metal::half3x2 _e109 = input_storage.val_mat3x2_;
    output.val_mat3x2_ = _e106 + _e109;
    metal::half3x3 _e115 = input_uniform.val_mat3x3_;
    metal::half3x3 _e118 = input_storage.val_mat3x3_;
    output.val_mat3x3_ = _e115 + _e118;
    metal::half3x4 _e124 = input_uniform.val_mat3x4_;
    metal::half3x4 _e127 = input_storage.val_mat3x4_;
    output.val_mat3x4_ = _e124 + _e127;
    metal::half4x2 _e133 = input_uniform.val_mat4x2_;
    metal::half4x2 _e136 = input_storage.val_mat4x2_;
    output.val_mat4x2_ = _e133 + _e136;
    metal::half4x3 _e142 = input_uniform.val_mat4x3_;
    metal::half4x3 _e145 = input_storage.val_mat4x3_;
    output.val_mat4x3_ = _e142 + _e145;
    metal::half4x4 _e151 = input_uniform.val_mat4x4_;
    metal::half4x4 _e154 = input_storage.val_mat4x4_;
    output.val_mat4x4_ = _e151 + _e154;
    type_16 _e160 = input_arrays.val_f16_array_2_;
    output_arrays.val_f16_array_2_ = _e160;
    half _e161 = val;
    half _e162 = val;
    val = _e161 + metal::abs(_e162);
    half _e165 = val;
    half _e166 = val;
    half _e167 = val;
    half _e168 = val;
    val = _e165 + metal::clamp(_e166, _e167, _e168);
    half _e171 = val;
    half _e172 = val;
    half _e174 = val;
    val = _e171 + metal::dot(metal::half2(_e172), metal::half2(_e174));
    half _e178 = val;
    half _e179 = val;
    half _e180 = val;
    val = _e178 + metal::max(_e179, _e180);
    half _e183 = val;
    half _e184 = val;
    half _e185 = val;
    val = _e183 + metal::min(_e184, _e185);
    half _e188 = val;
    half _e189 = val;
    val = _e188 + metal::sign(_e189);
    half _e192 = val;
    val = _e192 + 1.0h;
    metal::half2 _e197 = input_uniform.val_f16_2_;
    output.val_f16_2_ = static_cast<metal::half2>(static_cast<metal::float2>(_e197));
    metal::half3 _e204 = input_uniform.val_f16_3_;
    output.val_f16_3_ = static_cast<metal::half3>(static_cast<metal::float3>(_e204));
    metal::half4 _e211 = input_uniform.val_f16_4_;
    output.val_f16_4_ = static_cast<metal::half4>(static_cast<metal::float4>(_e211));
    metal::half2x2 _e220 = input_uniform.val_mat2x2_;
    output.val_mat2x2_ = metal::half2x2(metal::float2x2(_e220));
    metal::half2x3 _e227 = input_uniform.val_mat2x3_;
    output.val_mat2x3_ = metal::half2x3(metal::float2x3(_e227));
    metal::half2x4 _e234 = input_uniform.val_mat2x4_;
    output.val_mat2x4_ = metal::half2x4(metal::float2x4(_e234));
    metal::half3x2 _e241 = input_uniform.val_mat3x2_;
    output.val_mat3x2_ = metal::half3x2(metal::float3x2(_e241));
    metal::half3x3 _e248 = input_uniform.val_mat3x3_;
    output.val_mat3x3_ = metal::half3x3(metal::float3x3(_e248));
    metal::half3x4 _e255 = input_uniform.val_mat3x4_;
    output.val_mat3x4_ = metal::half3x4(metal::float3x4(_e255));
    metal::half4x2 _e262 = input_uniform.val_mat4x2_;
    output.val_mat4x2_ = metal::half4x2(metal::float4x2(_e262));
    metal::half4x3 _e269 = input_uniform.val_mat4x3_;
    output.val_mat4x3_ = metal::half4x3(metal::float4x3(_e269));
    metal::half4x4 _e276 = input_uniform.val_mat4x4_;
    output.val_mat4x4_ = metal::half4x4(metal::float4x4(_e276));
    half _e279 = val;
    local = _e279;
    half _e281 = local;
    output.final_value = _e281;
    return;
}
