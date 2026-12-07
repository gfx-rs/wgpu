// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct UniformCompatible {
    uint val_u32_;
    int val_i32_;
    float val_f32_;
    char _pad3[4];
    ulong val_u64_;
    char _pad4[8];
    metal::ulong2 val_u64_2_;
    char _pad5[16];
    metal::ulong3 val_u64_3_;
    metal::ulong4 val_u64_4_;
    long val_i64_;
    char _pad8[8];
    metal::long2 val_i64_2_;
    metal::long3 val_i64_3_;
    metal::long4 val_i64_4_;
    ulong final_value;
    char _pad12[24];
};
struct type_11 {
    ulong inner[2];
};
struct type_12 {
    long inner[2];
};
struct StorageCompatible {
    type_11 val_u64_array_2_;
    type_12 val_i64_array_2_;
};
constant ulong constant_variable = 20uL;
ulong naga_f2u64(float value) {
    return static_cast<ulong>(metal::clamp(value, 0.0, 18446743000000000000.0));
}

ulong naga_dot_ulong2(metal::ulong2 a, metal::ulong2 b) {
    return ( + a.x * b.x + a.y * b.y);
}

long naga_f2i64(float value) {
    return static_cast<long>(metal::clamp(value, -9223372000000000000.0, 9223371500000000000.0));
}

long naga_abs(long val) {
    return metal::select(as_type<long>(-as_type<ulong>(val)), val, val >= 0);
}

long naga_dot_long2(metal::long2 a, metal::long2 b) {
    return ( + a.x * b.x + a.y * b.y);
}


[[max_total_threads_per_threadgroup(1)]] kernel void main_(
  constant UniformCompatible& input_uniform [[user(fake0)]]
, device UniformCompatible const& input_storage [[user(fake0)]]
, device StorageCompatible const& input_arrays [[user(fake0)]]
, device UniformCompatible& output [[user(fake0)]]
, device StorageCompatible& output_arrays [[user(fake0)]]
) {
    ulong x = {};
    ulong val = {};
    ulong local = {};
    long x_1 = {};
    long val_1 = {};
    long local_1 = {};
    x = 67uL;
    val = 20uL;
    ulong _e3 = val;
    val = _e3 + ((31uL + 18446744073709551615uL) - 18446744073709551615uL);
    ulong _e10 = val;
    ulong _e11 = val;
    val = _e10 + (_e11 + 5uL);
    ulong _e15 = val;
    uint _e18 = input_uniform.val_u32_;
    ulong _e19 = val;
    val = _e15 + static_cast<ulong>(_e18 + static_cast<uint>(_e19));
    ulong _e24 = val;
    int _e27 = input_uniform.val_i32_;
    ulong _e28 = val;
    val = _e24 + static_cast<ulong>(as_type<int>(as_type<uint>(_e27) + as_type<uint>(static_cast<int>(_e28))));
    ulong _e33 = val;
    float _e36 = input_uniform.val_f32_;
    ulong _e37 = val;
    val = _e33 + naga_f2u64(_e36 + static_cast<float>(_e37));
    ulong _e42 = val;
    ulong _e45 = input_uniform.val_u64_;
    val = _e42 + metal::ulong3(_e45).z;
    ulong _e49 = val;
    long _e52 = input_uniform.val_i64_;
    val = _e49 + as_type<ulong>(_e52);
    ulong _e55 = val;
    metal::long2 _e58 = input_uniform.val_i64_2_;
    val = _e55 + as_type<metal::ulong2>(_e58).y;
    ulong _e62 = val;
    metal::long3 _e65 = input_uniform.val_i64_3_;
    val = _e62 + as_type<metal::ulong3>(_e65).z;
    ulong _e69 = val;
    metal::long4 _e72 = input_uniform.val_i64_4_;
    val = _e69 + as_type<metal::ulong4>(_e72).w;
    ulong _e80 = input_uniform.val_u64_;
    ulong _e83 = input_storage.val_u64_;
    output.val_u64_ = _e80 + _e83;
    metal::ulong2 _e89 = input_uniform.val_u64_2_;
    metal::ulong2 _e92 = input_storage.val_u64_2_;
    output.val_u64_2_ = _e89 + _e92;
    metal::ulong3 _e98 = input_uniform.val_u64_3_;
    metal::ulong3 _e101 = input_storage.val_u64_3_;
    output.val_u64_3_ = _e98 + _e101;
    metal::ulong4 _e107 = input_uniform.val_u64_4_;
    metal::ulong4 _e110 = input_storage.val_u64_4_;
    output.val_u64_4_ = _e107 + _e110;
    type_11 _e116 = input_arrays.val_u64_array_2_;
    output_arrays.val_u64_array_2_ = _e116;
    ulong _e117 = val;
    ulong _e118 = val;
    val = _e117 + metal::abs(_e118);
    ulong _e121 = val;
    ulong _e122 = val;
    ulong _e123 = val;
    ulong _e124 = val;
    val = _e121 + metal::clamp(_e122, _e123, _e124);
    ulong _e127 = val;
    ulong _e128 = val;
    ulong _e130 = val;
    val = _e127 + naga_dot_ulong2(metal::ulong2(_e128), metal::ulong2(_e130));
    ulong _e134 = val;
    ulong _e135 = val;
    ulong _e136 = val;
    val = _e134 + metal::max(_e135, _e136);
    ulong _e139 = val;
    ulong _e140 = val;
    ulong _e141 = val;
    val = _e139 + metal::min(_e140, _e141);
    ulong _e144 = val;
    local = _e144;
    ulong _e146 = local;
    x_1 = 60L;
    val_1 = 20L;
    long _e148 = val_1;
    val_1 = as_type<long>(as_type<ulong>(_e148) + as_type<ulong>(as_type<long>(as_type<ulong>(as_type<long>(as_type<ulong>(31L) - as_type<ulong>(1002003004005006L))) + as_type<ulong>(-9223372036854775807L))));
    long _e155 = val_1;
    long _e156 = val_1;
    val_1 = as_type<long>(as_type<ulong>(_e155) + as_type<ulong>(as_type<long>(as_type<ulong>(_e156) + as_type<ulong>(5L))));
    long _e160 = val_1;
    uint _e163 = input_uniform.val_u32_;
    long _e164 = val_1;
    val_1 = as_type<long>(as_type<ulong>(_e160) + as_type<ulong>(static_cast<long>(_e163 + static_cast<uint>(_e164))));
    long _e169 = val_1;
    int _e172 = input_uniform.val_i32_;
    long _e173 = val_1;
    val_1 = as_type<long>(as_type<ulong>(_e169) + as_type<ulong>(static_cast<long>(as_type<int>(as_type<uint>(_e172) + as_type<uint>(static_cast<int>(_e173))))));
    long _e178 = val_1;
    float _e181 = input_uniform.val_f32_;
    long _e182 = val_1;
    val_1 = as_type<long>(as_type<ulong>(_e178) + as_type<ulong>(naga_f2i64(_e181 + static_cast<float>(_e182))));
    long _e187 = val_1;
    long _e190 = input_uniform.val_i64_;
    val_1 = as_type<long>(as_type<ulong>(_e187) + as_type<ulong>(metal::long3(_e190).z));
    long _e194 = val_1;
    ulong _e197 = input_uniform.val_u64_;
    val_1 = as_type<long>(as_type<ulong>(_e194) + as_type<ulong>(as_type<long>(_e197)));
    long _e200 = val_1;
    metal::ulong2 _e203 = input_uniform.val_u64_2_;
    val_1 = as_type<long>(as_type<ulong>(_e200) + as_type<ulong>(as_type<metal::long2>(_e203).y));
    long _e207 = val_1;
    metal::ulong3 _e210 = input_uniform.val_u64_3_;
    val_1 = as_type<long>(as_type<ulong>(_e207) + as_type<ulong>(as_type<metal::long3>(_e210).z));
    long _e214 = val_1;
    metal::ulong4 _e217 = input_uniform.val_u64_4_;
    val_1 = as_type<long>(as_type<ulong>(_e214) + as_type<ulong>(as_type<metal::long4>(_e217).w));
    long _e221 = val_1;
    val_1 = as_type<long>(as_type<ulong>(_e221) + as_type<ulong>((-9223372036854775807L - 1L)));
    long _e228 = input_uniform.val_i64_;
    long _e231 = input_storage.val_i64_;
    output.val_i64_ = as_type<long>(as_type<ulong>(_e228) + as_type<ulong>(_e231));
    metal::long2 _e237 = input_uniform.val_i64_2_;
    metal::long2 _e240 = input_storage.val_i64_2_;
    output.val_i64_2_ = as_type<metal::long2>(as_type<metal::ulong2>(_e237) + as_type<metal::ulong2>(_e240));
    metal::long3 _e246 = input_uniform.val_i64_3_;
    metal::long3 _e249 = input_storage.val_i64_3_;
    output.val_i64_3_ = as_type<metal::long3>(as_type<metal::ulong3>(_e246) + as_type<metal::ulong3>(_e249));
    metal::long4 _e255 = input_uniform.val_i64_4_;
    metal::long4 _e258 = input_storage.val_i64_4_;
    output.val_i64_4_ = as_type<metal::long4>(as_type<metal::ulong4>(_e255) + as_type<metal::ulong4>(_e258));
    type_12 _e264 = input_arrays.val_i64_array_2_;
    output_arrays.val_i64_array_2_ = _e264;
    long _e265 = val_1;
    long _e266 = val_1;
    val_1 = as_type<long>(as_type<ulong>(_e265) + as_type<ulong>(naga_abs(_e266)));
    long _e269 = val_1;
    long _e270 = val_1;
    long _e271 = val_1;
    long _e272 = val_1;
    val_1 = as_type<long>(as_type<ulong>(_e269) + as_type<ulong>(metal::clamp(_e270, _e271, _e272)));
    long _e275 = val_1;
    long _e276 = val_1;
    long _e278 = val_1;
    val_1 = as_type<long>(as_type<ulong>(_e275) + as_type<ulong>(naga_dot_long2(metal::long2(_e276), metal::long2(_e278))));
    long _e282 = val_1;
    long _e283 = val_1;
    long _e284 = val_1;
    val_1 = as_type<long>(as_type<ulong>(_e282) + as_type<ulong>(metal::max(_e283, _e284)));
    long _e287 = val_1;
    long _e288 = val_1;
    long _e289 = val_1;
    val_1 = as_type<long>(as_type<ulong>(_e287) + as_type<ulong>(metal::min(_e288, _e289)));
    long _e292 = val_1;
    long _e293 = val_1;
    val_1 = as_type<long>(as_type<ulong>(_e292) + as_type<ulong>(metal::select(metal::select(long(-1), long(1), (_e293 > 0)), long(0), (_e293 == 0))));
    long _e296 = val_1;
    local_1 = _e296;
    long _e298 = local_1;
    output.final_value = _e146 + as_type<ulong>(_e298);
    return;
}
