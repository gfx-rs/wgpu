// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size1;
};

struct Input {
    metal::float4x3 m4_;
    metal::float2x3 m2_;
    metal::float3x4 wide;
    uint i;
    char _pad4[12];
};
typedef float type_5[1];

metal::float3 naga_matrix_column(metal::float4x3 matrix, uint column) {
    return matrix[column];
}

metal::float3 column(
    metal::float4x3 m,
    uint i
) {
    return naga_matrix_column(m, metal::min(unsigned(i), 3u));
}
metal::float3 naga_matrix_column(metal::float2x3 matrix, uint column) {
    return matrix[column];
}

metal::float3 naga_matrix_column(metal::float3x3 matrix, uint column) {
    return matrix[column];
}


kernel void main_(
  device Input const& input [[user(fake0)]]
, device type_5& output [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    metal::float3x3 global = {};
    metal::float2x3 variable = {};
    uint i_1 = input.i;
    metal::float4x3 value = input.m4_;
    output[0] = naga_matrix_column(value, metal::min(unsigned(i_1), 3u)).y;
    metal::float2x3 _e12 = input.m2_;
    variable = _e12;
    metal::float3 _e16 = naga_matrix_column(variable, metal::min(unsigned(i_1), 1u));
    variable[metal::min(unsigned(i_1), 1u)] = _e16 + metal::float3(1.0);
    float _e24 = naga_matrix_column(variable, metal::min(unsigned(i_1), 1u)).z;
    variable[metal::min(unsigned(i_1), 1u)].x = _e24;
    float _e29 = naga_matrix_column(variable, metal::min(unsigned(i_1), 1u)).x;
    output[1] = _e29;
    global[metal::min(unsigned(i_1), 2u)] = metal::float3(2.0);
    float _e39 = naga_matrix_column(global, metal::min(unsigned(i_1), 2u)).z;
    output[2] = _e39;
    metal::float3 _e42 = column(value, i_1);
    output[3] = _e42.x;
    float _e50 = input.m4_[i_1].x;
    output[4] = _e50;
    output[5] = value[1].x;
    metal::float3x4 wide = input.wide;
    output[6] = wide[metal::min(unsigned(i_1), 2u)].w;
    return;
}
