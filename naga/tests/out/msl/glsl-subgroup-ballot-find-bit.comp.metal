// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct Output {
    uint result;
};

struct main_Input {
};
[[max_total_threads_per_threadgroup(1)]] kernel void main_(
  uint gl_SubgroupInvocationID [[thread_index_in_simdgroup]]
, uint gl_SubgroupSize [[threads_per_simdgroup]]
, device Output& global [[user(fake0)]]
) {
    uint gl_SubgroupInvocationID_1 = {};
    uint gl_SubgroupSize_1 = {};
    metal::uint4 mask = {};
    uint lsb = {};
    uint msb = {};
    gl_SubgroupInvocationID_1 = gl_SubgroupInvocationID;
    gl_SubgroupSize_1 = gl_SubgroupSize;
    mask = metal::uint4 {};
    lsb = uint {};
    msb = uint {};
    uint _e8 = gl_SubgroupInvocationID_1;
    uint _e9 = gl_SubgroupSize_1;
    mask = metal::uint4(_e8, _e9, 3u, 4u);
    metal::uint4 _e14 = mask;
    uint unnamed = _e14.x;
    uint unnamed_1 = _e14.y;
    uint unnamed_2 = _e14.z;
    uint unnamed_3 = _e14.w;
    uint _e15 = (unnamed != 0u ? (((metal::ctz(unnamed) + 1) % 33) - 1) : (unnamed_1 != 0u ? (((metal::ctz(unnamed_1) + 1) % 33) - 1) + 32u : (unnamed_2 != 0u ? (((metal::ctz(unnamed_2) + 1) % 33) - 1) + 64u : (((metal::ctz(unnamed_3) + 1) % 33) - 1) + 96u)));
    lsb = _e15;
    metal::uint4 _e17 = mask;
    uint unnamed_4 = _e17.x;
    uint unnamed_5 = _e17.y;
    uint unnamed_6 = _e17.z;
    uint unnamed_7 = _e17.w;
    uint _e18 = (unnamed_7 != 0u ? metal::select(31 - metal::clz(unnamed_7), uint(-1), unnamed_7 == 0) + 96u : (unnamed_6 != 0u ? metal::select(31 - metal::clz(unnamed_6), uint(-1), unnamed_6 == 0) + 64u : (unnamed_5 != 0u ? metal::select(31 - metal::clz(unnamed_5), uint(-1), unnamed_5 == 0) + 32u : metal::select(31 - metal::clz(unnamed_4), uint(-1), unnamed_4 == 0))));
    msb = _e18;
    uint _e20 = lsb;
    uint _e21 = msb;
    global.result = _e20 + _e21;
    return;
}
