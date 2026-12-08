// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct UniformCompatible {
    uint val_u32_;
    int val_i32_;
    float val_f32_;
    ushort val_u16_;
    char _pad4[2];
    metal::ushort2 val_u16_2_;
    char _pad5[4];
    metal::ushort3 val_u16_3_;
    metal::ushort4 val_u16_4_;
    short val_i16_;
    char _pad8[2];
    metal::short2 val_i16_2_;
    metal::short3 val_i16_3_;
    metal::short4 val_i16_4_;
    ushort final_value;
    char _pad12[6];
};
struct type_11 {
    ushort inner[2];
};
struct type_12 {
    short inner[2];
};
struct StorageCompatible {
    type_11 val_u16_array_2_;
    type_12 val_i16_array_2_;
};
struct type_13 {
    short inner[4];
};
constant ushort constant_variable = static_cast<ushort>(20);
constant short f16_to_i16_clamped = static_cast<short>(32767);
ushort naga_div(ushort lhs, ushort rhs) {
    return lhs / metal::select(rhs, ushort(1), rhs == ushort(0));
}

ushort naga_mod(ushort lhs, ushort rhs) {
    return lhs % metal::select(rhs, ushort(1), rhs == ushort(0));
}

short naga_abs(short val) {
    return metal::select(as_type<short>(static_cast<ushort>(-as_type<ushort>(val))), val, val >= short(0));
}

short naga_div(short lhs, short rhs) {
    return lhs / metal::select(rhs, short(1), (lhs == static_cast<short>(-32768) & rhs == short(-1)) | (rhs == short(0)));
}

short naga_mod(short lhs, short rhs) {
    short divisor = metal::select(rhs, short(1), (lhs == static_cast<short>(-32768) & rhs == short(-1)) | (rhs == short(0)));
    return lhs - (lhs / divisor) * divisor;
}

short naga_neg(short val) {
    return as_type<short>(static_cast<ushort>(-as_type<ushort>(val)));
}


struct main_Input {
};
[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  uint subgroup_invocation_id [[thread_index_in_simdgroup]]
, uint local_invocation_index [[thread_index_in_threadgroup]]
, constant UniformCompatible& input_uniform [[user(fake0)]]
, device UniformCompatible const& input_storage [[user(fake0)]]
, device StorageCompatible const& input_arrays [[user(fake0)]]
, device UniformCompatible& output [[user(fake0)]]
, device StorageCompatible& output_arrays [[user(fake0)]]
, threadgroup ushort& shared_val
) {
    short sg_val = {};
    ushort sg_uval = {};
    ushort x = {};
    ushort val = {};
    ushort local = {};
    short x_1 = {};
    short val_1 = {};
    type_13 arr = {};
    short local_1 = {};
    if (local_invocation_index == 0u) {
        shared_val = static_cast<ushort>(0);
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    shared_val = static_cast<ushort>(0);
    x = static_cast<ushort>(67);
    val = static_cast<ushort>(20);
    ushort _e6 = val;
    val = _e6 + static_cast<ushort>(5);
    ushort _e9 = val;
    uint _e12 = input_uniform.val_u32_;
    val = _e9 + static_cast<ushort>(_e12);
    ushort _e15 = val;
    int _e18 = input_uniform.val_i32_;
    val = _e15 + static_cast<ushort>(_e18);
    ushort _e21 = val;
    ushort _e24 = input_uniform.val_u16_;
    val = _e21 + metal::ushort3(_e24).z;
    ushort _e32 = input_uniform.val_u16_;
    ushort _e35 = input_storage.val_u16_;
    output.val_u16_ = _e32 + _e35;
    metal::ushort2 _e41 = input_uniform.val_u16_2_;
    metal::ushort2 _e44 = input_storage.val_u16_2_;
    output.val_u16_2_ = _e41 + _e44;
    metal::ushort3 _e50 = input_uniform.val_u16_3_;
    metal::ushort3 _e53 = input_storage.val_u16_3_;
    output.val_u16_3_ = _e50 + _e53;
    metal::ushort4 _e59 = input_uniform.val_u16_4_;
    metal::ushort4 _e62 = input_storage.val_u16_4_;
    output.val_u16_4_ = _e59 + _e62;
    type_11 _e68 = input_arrays.val_u16_array_2_;
    output_arrays.val_u16_array_2_ = _e68;
    ushort _e69 = val;
    val = metal::abs(_e69);
    ushort _e71 = val;
    ushort _e72 = val;
    val = metal::max(_e71, _e72);
    ushort _e74 = val;
    ushort _e75 = val;
    val = metal::min(_e74, _e75);
    ushort _e77 = val;
    ushort _e78 = val;
    ushort _e79 = val;
    val = metal::clamp(_e77, _e78, _e79);
    ushort _e81 = val;
    val = _e81 - static_cast<ushort>(1);
    ushort _e84 = val;
    val = _e84 * static_cast<ushort>(2);
    ushort _e87 = val;
    val = naga_div(_e87, static_cast<ushort>(3));
    ushort _e90 = val;
    val = naga_mod(_e90, static_cast<ushort>(4));
    ushort _e93 = val;
    val = _e93 & static_cast<ushort>(255);
    ushort _e96 = val;
    val = _e96 | static_cast<ushort>(16);
    ushort _e99 = val;
    val = _e99 ^ static_cast<ushort>(1);
    ushort _e104 = val;
    output.val_u32_ = static_cast<uint>(_e104);
    ushort _e108 = val;
    output.val_i32_ = static_cast<int>(_e108);
    ushort _e112 = val;
    output.val_f32_ = static_cast<float>(_e112);
    uint _e116 = output.val_u32_;
    val = static_cast<ushort>(_e116);
    ushort _e118 = val;
    local = _e118;
    ushort _e120 = local;
    x_1 = static_cast<short>(60);
    val_1 = static_cast<short>(20);
    arr = type_13 {{static_cast<short>(1), static_cast<short>(2), static_cast<short>(3), static_cast<short>(4)}};
    short _e127 = val_1;
    val_1 = as_type<short>(static_cast<ushort>(as_type<ushort>(static_cast<ushort>(_e127)) + as_type<ushort>(static_cast<ushort>(static_cast<short>(5)))));
    short _e130 = val_1;
    uint _e133 = input_uniform.val_u32_;
    val_1 = as_type<short>(static_cast<ushort>(as_type<ushort>(static_cast<ushort>(_e130)) + as_type<ushort>(static_cast<ushort>(static_cast<short>(_e133)))));
    short _e136 = val_1;
    int _e139 = input_uniform.val_i32_;
    val_1 = as_type<short>(static_cast<ushort>(as_type<ushort>(static_cast<ushort>(_e136)) + as_type<ushort>(static_cast<ushort>(static_cast<short>(_e139)))));
    short _e142 = val_1;
    short _e145 = input_uniform.val_i16_;
    val_1 = as_type<short>(static_cast<ushort>(as_type<ushort>(static_cast<ushort>(_e142)) + as_type<ushort>(static_cast<ushort>(metal::short3(_e145).z))));
    short _e153 = input_uniform.val_i16_;
    short _e156 = input_storage.val_i16_;
    output.val_i16_ = as_type<short>(static_cast<ushort>(as_type<ushort>(static_cast<ushort>(_e153)) + as_type<ushort>(static_cast<ushort>(_e156))));
    metal::short2 _e162 = input_uniform.val_i16_2_;
    metal::short2 _e165 = input_storage.val_i16_2_;
    output.val_i16_2_ = as_type<metal::short2>(static_cast<metal::ushort2>(as_type<metal::ushort2>(static_cast<metal::ushort2>(_e162)) + as_type<metal::ushort2>(static_cast<metal::ushort2>(_e165))));
    metal::short3 _e171 = input_uniform.val_i16_3_;
    metal::short3 _e174 = input_storage.val_i16_3_;
    output.val_i16_3_ = as_type<metal::short3>(static_cast<metal::ushort3>(as_type<metal::ushort3>(static_cast<metal::ushort3>(_e171)) + as_type<metal::ushort3>(static_cast<metal::ushort3>(_e174))));
    metal::short4 _e180 = input_uniform.val_i16_4_;
    metal::short4 _e183 = input_storage.val_i16_4_;
    output.val_i16_4_ = as_type<metal::short4>(static_cast<metal::ushort4>(as_type<metal::ushort4>(static_cast<metal::ushort4>(_e180)) + as_type<metal::ushort4>(static_cast<metal::ushort4>(_e183))));
    type_12 _e189 = input_arrays.val_i16_array_2_;
    output_arrays.val_i16_array_2_ = _e189;
    short _e190 = val_1;
    val_1 = naga_abs(_e190);
    short _e192 = val_1;
    short _e193 = val_1;
    val_1 = metal::max(_e192, _e193);
    short _e195 = val_1;
    short _e196 = val_1;
    val_1 = metal::min(_e195, _e196);
    short _e198 = val_1;
    short _e199 = val_1;
    short _e200 = val_1;
    val_1 = metal::clamp(_e198, _e199, _e200);
    short _e202 = val_1;
    val_1 = metal::select(metal::select(short(-1), short(1), (_e202 > 0)), short(0), (_e202 == 0));
    short _e204 = val_1;
    val_1 = as_type<short>(static_cast<ushort>(as_type<ushort>(static_cast<ushort>(_e204)) - as_type<ushort>(static_cast<ushort>(static_cast<short>(1)))));
    short _e207 = val_1;
    val_1 = as_type<short>(static_cast<ushort>(as_type<ushort>(static_cast<ushort>(_e207)) * as_type<ushort>(static_cast<ushort>(static_cast<short>(2)))));
    short _e210 = val_1;
    val_1 = naga_div(_e210, static_cast<short>(3));
    short _e213 = val_1;
    val_1 = naga_mod(_e213, static_cast<short>(4));
    short _e216 = val_1;
    val_1 = _e216 & static_cast<short>(255);
    short _e219 = val_1;
    val_1 = _e219 | static_cast<short>(16);
    short _e222 = val_1;
    val_1 = _e222 ^ static_cast<short>(1);
    short _e225 = val_1;
    val_1 = _e225 << 2u;
    short _e228 = val_1;
    val_1 = _e228 >> 1u;
    short _e231 = val_1;
    val_1 = naga_neg(_e231);
    short _e233 = val_1;
    val_1 = (_e233 < static_cast<short>(0)) ? static_cast<short>(2) : static_cast<short>(1);
    short _e241 = val_1;
    arr.inner[0] = _e241;
    short _e243 = arr.inner[1];
    val_1 = _e243;
    short _e246 = arr.inner[static_cast<ushort>(1)];
    val_1 = _e246;
    short _e249 = val_1;
    output.val_u32_ = static_cast<uint>(_e249);
    short _e253 = val_1;
    output.val_i32_ = static_cast<int>(_e253);
    short _e257 = val_1;
    output.val_f32_ = static_cast<float>(_e257);
    uint _e261 = output.val_u32_;
    val_1 = static_cast<short>(_e261);
    short _e263 = val_1;
    val_1 = as_type<short>(as_type<ushort>(_e263));
    metal::short2 _e268 = input_uniform.val_i16_2_;
    metal::short2 _e271 = input_uniform.val_i16_2_;
    output.val_i16_2_ = as_type<metal::short2>(static_cast<metal::ushort2>(as_type<metal::ushort2>(static_cast<metal::ushort2>(as_type<metal::short2>(static_cast<metal::ushort2>(as_type<metal::ushort2>(static_cast<metal::ushort2>(_e268)) + as_type<metal::ushort2>(static_cast<metal::ushort2>(_e271)))))) * as_type<metal::ushort2>(static_cast<metal::ushort2>(metal::short2(static_cast<short>(2))))));
    short _e278 = val_1;
    local_1 = _e278;
    short _e280 = local_1;
    output.final_value = _e120 + static_cast<ushort>(_e280);
    sg_val = static_cast<short>(subgroup_invocation_id);
    short _e286 = sg_val;
    short _e309 = metal::simd_sum(_e286);
    sg_val = _e309;
    short _e287 = sg_val;
    short _e310 = metal::simd_product(_e287);
    sg_val = _e310;
    short _e288 = sg_val;
    short _e311 = metal::simd_min(_e288);
    sg_val = _e311;
    short _e289 = sg_val;
    short _e312 = metal::simd_max(_e289);
    sg_val = _e312;
    short _e290 = sg_val;
    short _e313 = metal::simd_prefix_exclusive_sum(_e290);
    sg_val = _e313;
    short _e291 = sg_val;
    short _e314 = metal::simd_prefix_inclusive_sum(_e291);
    sg_val = _e314;
    short _e292 = sg_val;
    short _e315 = metal::simd_broadcast_first(_e292);
    sg_val = _e315;
    short _e293 = sg_val;
    short _e317 = metal::simd_broadcast(_e293, 4u);
    sg_val = _e317;
    sg_uval = static_cast<ushort>(subgroup_invocation_id);
    ushort _e296 = sg_uval;
    ushort _e318 = metal::simd_sum(_e296);
    sg_uval = _e318;
    ushort _e297 = sg_uval;
    ushort _e319 = metal::simd_min(_e297);
    sg_uval = _e319;
    ushort _e298 = sg_uval;
    ushort _e320 = metal::simd_max(_e298);
    sg_uval = _e320;
    short _e301 = sg_val;
    output.val_i16_ = _e301;
    ushort _e304 = sg_uval;
    output.val_u16_ = _e304;
    return;
}
