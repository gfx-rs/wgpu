// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


kernel void main_(
) {
    bool a = {};
    bool b = {};
    bool c = {};
    bool a_1 = {};
    bool d = {};
    bool e = {};
    uint counter = {};
    metal::uint2 loop_bound = metal::uint2(4294967295u);
    metal::uint2 loop_bound_1 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_2 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_3 = metal::uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (!loop_init) {
            if (true) {
                break;
            }
        }
        loop_init = false;
        {
            metal::uint2 _e41 = loop_bound;
            loop_bound = _e41 - metal::uint2((_e41.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e41 == metal::uint2(0u))) {
                break;
            }
        }
    }
    a = false;
    bool _e4 = a;
    b = bool {};
    c = bool {};
    bool loop_init_1 = true;
    while(true) {
        if (!loop_init_1) {
            b = _e4;
            bool _e6 = b;
            c = _e4 != _e6;
            bool _e9 = c;
            if (_e4 == _e9) {
                break;
            }
        }
        loop_init_1 = false;
        {
            metal::uint2 _e53 = loop_bound_1;
            loop_bound_1 = _e53 - metal::uint2((_e53.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e53 == metal::uint2(0u))) {
                break;
            }
        }
    }
    a_1 = false;
    bool _e16 = a_1;
    d = bool {};
    e = bool {};
    bool loop_init_2 = true;
    while(true) {
        if (!loop_init_2) {
            bool _e21 = e;
            if (_e16 == _e21) {
                break;
            }
        }
        loop_init_2 = false;
        {
            metal::uint2 _e65 = loop_bound_2;
            loop_bound_2 = _e65 - metal::uint2((_e65.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e65 == metal::uint2(0u))) {
                break;
            }
        }
        d = _e16;
        bool _e18 = d;
        e = _e16 != _e18;
    }
    counter = 0u;
    bool loop_init_3 = true;
    while(true) {
        if (!loop_init_3) {
            uint _e32 = counter;
            if (_e32 == 5u) {
                break;
            }
        }
        loop_init_3 = false;
        {
            metal::uint2 _e77 = loop_bound_3;
            loop_bound_3 = _e77 - metal::uint2((_e77.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e77 == metal::uint2(0u))) {
                break;
            }
        }
        uint _e29 = counter;
        counter = _e29 + 1u;
    }
    return;
}
