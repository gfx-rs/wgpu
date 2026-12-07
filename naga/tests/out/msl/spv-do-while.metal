// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


fragment void main_(
) {
    bool param = {};
    metal::uint2 loop_bound = metal::uint2(4294967295u);
    param = bool {};
    param = false;
    bool loop_init = true;
    while(true) {
        if (!loop_init) {
            bool _e2 = param;
            if (!(_e2)) {
                break;
            }
        }
        loop_init = false;
        {
            metal::uint2 _e11 = loop_bound;
            loop_bound = _e11 - metal::uint2((_e11.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e11 == metal::uint2(0u))) {
                break;
            }
        }
        continue;
    }
}
