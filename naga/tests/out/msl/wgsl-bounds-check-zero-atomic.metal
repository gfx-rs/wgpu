// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;
struct DefaultConstructible {
    template<typename T>
    operator T() && {
        return T {};
    }
};

struct _mslBufferSizes {
    uint size0;
};

struct type_2 {
    metal::atomic_uint inner[10];
};
typedef metal::atomic_uint type_3[1];
struct Globals {
    metal::atomic_uint a;
    type_2 b;
    type_3 c;
};

kernel void main_(
  device Globals& globals [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    uint local = {};
    int i = {};
    uint local_1 = {};
    int i_1 = {};
    uint local_2 = {};
    uint local_3 = {};
    int i_2 = {};
    uint local_4 = {};
    int i_3 = {};
    uint local_5 = {};
    uint local_6 = {};
    uint local_7 = {};
    uint _e7 = metal::atomic_fetch_add_explicit(&globals.a, 1u, metal::memory_order_relaxed);
    local = _e7;
    i = 1;
    int _e10 = i;
    uint _e15 = uint(_e10) < 10 ? metal::atomic_fetch_add_explicit(&globals.b.inner[_e10], 1u, metal::memory_order_relaxed) : DefaultConstructible();
    local_1 = _e15;
    i_1 = 1;
    int _e18 = i_1;
    uint _e23 = uint(_e18) < 1 + (_buffer_sizes.size0 - 44 - 4) / 4 ? metal::atomic_fetch_add_explicit(&globals.c[_e18], 1u, metal::memory_order_relaxed) : DefaultConstructible();
    local_2 = _e23;
    uint _e28 = metal::atomic_exchange_explicit(&globals.a, 1u, metal::memory_order_relaxed);
    local_3 = _e28;
    i_2 = 1;
    int _e31 = i_2;
    uint _e36 = uint(_e31) < 10 ? metal::atomic_exchange_explicit(&globals.b.inner[_e31], 1u, metal::memory_order_relaxed) : DefaultConstructible();
    local_4 = _e36;
    i_3 = 1;
    int _e39 = i_3;
    uint _e44 = uint(_e39) < 1 + (_buffer_sizes.size0 - 44 - 4) / 4 ? metal::atomic_exchange_explicit(&globals.c[_e39], 1u, metal::memory_order_relaxed) : DefaultConstructible();
    local_5 = _e44;
    uint _e50 = uint(1000) < 1 + (_buffer_sizes.size0 - 44 - 4) / 4 ? metal::atomic_fetch_add_explicit(&globals.c[1000], 1u, metal::memory_order_relaxed) : DefaultConstructible();
    local_6 = _e50;
    uint _e56 = uint(1000) < 1 + (_buffer_sizes.size0 - 44 - 4) / 4 ? metal::atomic_exchange_explicit(&globals.c[1000], 1u, metal::memory_order_relaxed) : DefaultConstructible();
    local_7 = _e56;
    return;
}
