// language: metal2.1
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


[[max_total_threads_per_threadgroup(1)]] kernel void main_(
) {
    uint local = {};
    packed_uchar4 reinterpreted_packed_uchar4_e0 = as_type<packed_uchar4>(3u);
    packed_uchar4 reinterpreted_packed_uchar4_e1 = as_type<packed_uchar4>(4u);
    uint _e2 = ( + reinterpreted_packed_uchar4_e0[0] * reinterpreted_packed_uchar4_e1[0] + reinterpreted_packed_uchar4_e0[1] * reinterpreted_packed_uchar4_e1[1] + reinterpreted_packed_uchar4_e0[2] * reinterpreted_packed_uchar4_e1[2] + reinterpreted_packed_uchar4_e0[3] * reinterpreted_packed_uchar4_e1[3]);
    uint _e4 = 7u + _e2;
    uint _e6 = 8u + _e2;
    packed_uchar4 reinterpreted_packed_uchar4_e4 = as_type<packed_uchar4>(_e4);
    packed_uchar4 reinterpreted_packed_uchar4_e6 = as_type<packed_uchar4>(_e6);
    local = ( + reinterpreted_packed_uchar4_e4[0] * reinterpreted_packed_uchar4_e6[0] + reinterpreted_packed_uchar4_e4[1] * reinterpreted_packed_uchar4_e6[1] + reinterpreted_packed_uchar4_e4[2] * reinterpreted_packed_uchar4_e6[2] + reinterpreted_packed_uchar4_e4[3] * reinterpreted_packed_uchar4_e6[3]);
    uint c = local;
    return;
}
