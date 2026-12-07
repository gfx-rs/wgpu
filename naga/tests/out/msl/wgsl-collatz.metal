// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

typedef uint type_1[1];
struct PrimeIndices {
    type_1 data;
};
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
kernel void main_(
  metal::uint3 global_id [[thread_position_in_grid]]
, device PrimeIndices& v_indices [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    uint n_base = {};
    uint n = {};
    uint i = {};
    uint local = {};
    metal::uint2 loop_bound = metal::uint2(4294967295u);
    uint _e9 = v_indices.data[global_id.x];
    n_base = _e9;
    uint _e11 = n_base;
    n = uint {};
    i = 0u;
    n = _e11;
    while(true) {
        {
            metal::uint2 _e15 = loop_bound;
            loop_bound = _e15 - metal::uint2((_e15.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e15 == metal::uint2(0u))) {
                break;
            }
        }
        uint _e25 = n;
        if (_e25 > 1u) {
        } else {
            break;
        }
        {
            uint _e28 = n;
            if (naga_mod(_e28, 2u) == 0u) {
                uint _e33 = n;
                n = naga_div(_e33, 2u);
            } else {
                uint _e37 = n;
                n = (3u * _e37) + 1u;
            }
            uint _e42 = i;
            i = _e42 + 1u;
        }
    }
    uint _e45 = i;
    local = _e45;
    uint _e47 = local;
    v_indices.data[global_id.x] = _e47;
    return;
}
