// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

constant half MIN_F16_ = -65504.0h;
constant half MAX_F16_ = 65504.0h;
constant float MIN_F32_ = -340282350000000000000000000000000000000.0;
constant float MAX_F32_ = 340282350000000000000000000000000000000.0;
int naga_f2i32(half value) {
    return static_cast<int>(metal::clamp(value, -65504.0h, 65504.0h));
}

uint naga_f2u32(half value) {
    return static_cast<uint>(metal::clamp(value, 0.0h, 65504.0h));
}

long naga_f2i64(half value) {
    return static_cast<long>(metal::clamp(value, -65504.0h, 65504.0h));
}

ulong naga_f2u64(half value) {
    return static_cast<ulong>(metal::clamp(value, 0.0h, 65504.0h));
}

int naga_f2i32(float value) {
    return static_cast<int>(metal::clamp(value, -2147483600.0, 2147483500.0));
}

uint naga_f2u32(float value) {
    return static_cast<uint>(metal::clamp(value, 0.0, 4294967000.0));
}

long naga_f2i64(float value) {
    return static_cast<long>(metal::clamp(value, -9223372000000000000.0, 9223371500000000000.0));
}

ulong naga_f2u64(float value) {
    return static_cast<ulong>(metal::clamp(value, 0.0, 18446743000000000000.0));
}

metal::int2 naga_f2i32(metal::half2 value) {
    return static_cast<metal::int2>(metal::clamp(value, -65504.0h, 65504.0h));
}

metal::uint2 naga_f2u32(metal::half2 value) {
    return static_cast<metal::uint2>(metal::clamp(value, 0.0h, 65504.0h));
}

metal::long2 naga_f2i64(metal::half2 value) {
    return static_cast<metal::long2>(metal::clamp(value, -65504.0h, 65504.0h));
}

metal::ulong2 naga_f2u64(metal::half2 value) {
    return static_cast<metal::ulong2>(metal::clamp(value, 0.0h, 65504.0h));
}

metal::int2 naga_f2i32(metal::float2 value) {
    return static_cast<metal::int2>(metal::clamp(value, -2147483600.0, 2147483500.0));
}

metal::uint2 naga_f2u32(metal::float2 value) {
    return static_cast<metal::uint2>(metal::clamp(value, 0.0, 4294967000.0));
}

metal::long2 naga_f2i64(metal::float2 value) {
    return static_cast<metal::long2>(metal::clamp(value, -9223372000000000000.0, 9223371500000000000.0));
}

metal::ulong2 naga_f2u64(metal::float2 value) {
    return static_cast<metal::ulong2>(metal::clamp(value, 0.0, 18446743000000000000.0));
}


kernel void main_(
) {
    int min_f16_to_i32_ = {};
    int max_f16_to_i32_ = {};
    uint min_f16_to_u32_ = {};
    uint max_f16_to_u32_ = {};
    long min_f16_to_i64_ = {};
    long max_f16_to_i64_ = {};
    ulong min_f16_to_u64_ = {};
    ulong max_f16_to_u64_ = {};
    int min_f32_to_i32_ = {};
    int max_f32_to_i32_ = {};
    uint min_f32_to_u32_ = {};
    uint max_f32_to_u32_ = {};
    long min_f32_to_i64_ = {};
    long max_f32_to_i64_ = {};
    ulong min_f32_to_u64_ = {};
    ulong max_f32_to_u64_ = {};
    int min_abstract_float_to_i32_ = {};
    int max_abstract_float_to_i32_ = {};
    uint min_abstract_float_to_u32_ = {};
    uint max_abstract_float_to_u32_ = {};
    long min_abstract_float_to_i64_ = {};
    long max_abstract_float_to_i64_ = {};
    ulong min_abstract_float_to_u64_ = {};
    ulong max_abstract_float_to_u64_ = {};
    half f = {};
    int local = {};
    half f_1 = {};
    uint local_1 = {};
    half f_2 = {};
    long local_2 = {};
    half f_3 = {};
    ulong local_3 = {};
    float f_4 = {};
    int local_4 = {};
    float f_5 = {};
    uint local_5 = {};
    float f_6 = {};
    long local_6 = {};
    float f_7 = {};
    ulong local_7 = {};
    metal::half2 f_8 = {};
    metal::int2 local_8 = {};
    metal::half2 f_9 = {};
    metal::uint2 local_9 = {};
    metal::half2 f_10 = {};
    metal::long2 local_10 = {};
    metal::half2 f_11 = {};
    metal::ulong2 local_11 = {};
    metal::float2 f_12 = {};
    metal::int2 local_12 = {};
    metal::float2 f_13 = {};
    metal::uint2 local_13 = {};
    metal::float2 f_14 = {};
    metal::long2 local_14 = {};
    metal::float2 f_15 = {};
    metal::ulong2 local_15 = {};
    min_f16_to_i32_ = -65504;
    max_f16_to_i32_ = 65504;
    min_f16_to_u32_ = 0u;
    max_f16_to_u32_ = 65504u;
    min_f16_to_i64_ = -65504L;
    max_f16_to_i64_ = 65504L;
    min_f16_to_u64_ = 0uL;
    max_f16_to_u64_ = 65504uL;
    min_f32_to_i32_ = (-2147483647 - 1);
    max_f32_to_i32_ = 2147483520;
    min_f32_to_u32_ = 0u;
    max_f32_to_u32_ = 4294967040u;
    min_f32_to_i64_ = (-9223372036854775807L - 1L);
    max_f32_to_i64_ = 9223371487098961920L;
    min_f32_to_u64_ = 0uL;
    max_f32_to_u64_ = 18446742974197923840uL;
    min_abstract_float_to_i32_ = (-2147483647 - 1);
    max_abstract_float_to_i32_ = 2147483647;
    min_abstract_float_to_u32_ = 0u;
    max_abstract_float_to_u32_ = 4294967295u;
    min_abstract_float_to_i64_ = (-9223372036854775807L - 1L);
    max_abstract_float_to_i64_ = 9223372036854774784L;
    min_abstract_float_to_u64_ = 0uL;
    max_abstract_float_to_u64_ = 18446744073709549568uL;
    f = 1.0h;
    half _e81 = f;
    local = naga_f2i32(_e81);
    f_1 = 1.0h;
    half _e85 = f_1;
    local_1 = naga_f2u32(_e85);
    f_2 = 1.0h;
    half _e89 = f_2;
    local_2 = naga_f2i64(_e89);
    f_3 = 1.0h;
    half _e93 = f_3;
    local_3 = naga_f2u64(_e93);
    f_4 = 1.0;
    float _e97 = f_4;
    local_4 = naga_f2i32(_e97);
    f_5 = 1.0;
    float _e101 = f_5;
    local_5 = naga_f2u32(_e101);
    f_6 = 1.0;
    float _e105 = f_6;
    local_6 = naga_f2i64(_e105);
    f_7 = 1.0;
    float _e109 = f_7;
    local_7 = naga_f2u64(_e109);
    f_8 = metal::half2(1.0h, 2.0h);
    metal::half2 _e113 = f_8;
    local_8 = naga_f2i32(_e113);
    f_9 = metal::half2(1.0h, 2.0h);
    metal::half2 _e117 = f_9;
    local_9 = naga_f2u32(_e117);
    f_10 = metal::half2(1.0h, 2.0h);
    metal::half2 _e121 = f_10;
    local_10 = naga_f2i64(_e121);
    f_11 = metal::half2(1.0h, 2.0h);
    metal::half2 _e125 = f_11;
    local_11 = naga_f2u64(_e125);
    f_12 = metal::float2(1.0, 2.0);
    metal::float2 _e129 = f_12;
    local_12 = naga_f2i32(_e129);
    f_13 = metal::float2(1.0, 2.0);
    metal::float2 _e133 = f_13;
    local_13 = naga_f2u32(_e133);
    f_14 = metal::float2(1.0, 2.0);
    metal::float2 _e137 = f_14;
    local_14 = naga_f2i64(_e137);
    f_15 = metal::float2(1.0, 2.0);
    metal::float2 _e141 = f_15;
    local_15 = naga_f2u64(_e141);
    return;
}
