// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


struct main_Input {
};
[[max_total_threads_per_threadgroup(1)]] kernel void main_(
  uint param [[simdgroups_per_threadgroup]]
, uint param_1 [[simdgroup_index_in_threadgroup]]
, uint param_2 [[threads_per_simdgroup]]
, uint param_3 [[thread_index_in_simdgroup]]
) {
    uint global = {};
    uint global_1 = {};
    uint global_2 = {};
    uint global_3 = {};
    global = param;
    global_1 = param_1;
    global_2 = param_2;
    global_3 = param_3;
    uint _e14 = global_2;
    uint _e15 = global_3;
    metal::threadgroup_barrier(metal::mem_flags::mem_none);
    metal::uint4 _e18 = metal::uint4(as_type<metal::uint2>((uint64_t)metal::simd_ballot((_e15 & 1u) == 1u)), 0, 0);
    metal::uint4 _e19 = metal::uint4(as_type<metal::uint2>((uint64_t)metal::simd_ballot(true)), 0, 0);
    bool _e21 = metal::simd_all(_e15 != 0u);
    bool _e23 = metal::simd_any(_e15 == 0u);
    uint _e24 = metal::simd_sum(_e15);
    uint _e25 = metal::simd_product(_e15);
    uint _e26 = metal::simd_min(_e15);
    uint _e27 = metal::simd_max(_e15);
    uint _e28 = metal::simd_and(_e15);
    uint _e29 = metal::simd_or(_e15);
    uint _e30 = metal::simd_xor(_e15);
    uint _e31 = metal::simd_prefix_exclusive_sum(_e15);
    uint _e32 = metal::simd_prefix_exclusive_product(_e15);
    uint _e33 = metal::simd_prefix_inclusive_sum(_e15);
    uint _e34 = metal::simd_prefix_inclusive_product(_e15);
    uint _e35 = metal::simd_broadcast_first(_e15);
    uint _e36 = metal::simd_broadcast(_e15, 4u);
    uint _e39 = metal::simd_shuffle(_e15, (_e14 - 1u) - _e15);
    uint _e40 = metal::simd_shuffle_down(_e15, 1u);
    uint _e41 = metal::simd_shuffle_up(_e15, 1u);
    uint _e43 = metal::simd_shuffle_xor(_e15, _e14 - 1u);
}
