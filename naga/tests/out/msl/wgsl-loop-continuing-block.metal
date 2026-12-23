// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct type_2 {
    int inner[4];
};
struct _atomic_compare_exchange_result_Uint_4_ {
    uint old_value;
    bool exchanged;
    char _pad2[3];
};
struct Pair {
    int a;
    char _pad1[4];
    metal::float2 b;
};
struct type_9 {
    int inner[2];
};

template <typename A>
_atomic_compare_exchange_result_Uint_4_ naga_atomic_compare_exchange_weak_explicit(
    device A *atomic_ptr,
    uint cmp,
    uint v
) {
    bool swapped = metal::atomic_compare_exchange_weak_explicit(
        atomic_ptr, &cmp, v,
        metal::memory_order_relaxed, metal::memory_order_relaxed
    );
    return _atomic_compare_exchange_result_Uint_4_{cmp, swapped};
}
template <typename A>
_atomic_compare_exchange_result_Uint_4_ naga_atomic_compare_exchange_weak_explicit(
    threadgroup A *atomic_ptr,
    uint cmp,
    uint v
) {
    bool swapped = metal::atomic_compare_exchange_weak_explicit(
        atomic_ptr, &cmp, v,
        metal::memory_order_relaxed, metal::memory_order_relaxed
    );
    return _atomic_compare_exchange_result_Uint_4_{cmp, swapped};
}

int f(
    int x
) {
    return as_type<int>(as_type<uint>(x) * as_type<uint>(2));
}

void named(
) {
    int a = 0;
    bool cmp = {};
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            if (cmp) {
                break;
            }
        }
        loop_init = false;
        int _e2 = a;
        cmp = _e2 < 8;
        if (cmp) {
            int _e5 = a;
            a = as_type<int>(as_type<uint>(_e5) + as_type<uint>(1));
        }
    }
    return;
}

void call_result(
) {
    int a_1 = 0;
    int v = {};
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            if (v > 10) {
                break;
            }
        }
        loop_init_1 = false;
        int _e2 = a_1;
        v = f(_e2);
        int _e4 = a_1;
        a_1 = as_type<int>(as_type<uint>(_e4) + as_type<uint>(1));
    }
    return;
}

void through_pointer(
) {
    type_2 arr = type_2 {{0, 1, 2, 3}};
    int i = 0;
    int _e8 = {};
    uint2 loop_bound_2 = uint2(4294967295u);
    bool loop_init_2 = true;
    while(true) {
        if (metal::all(loop_bound_2 == uint2(0u))) { break; }
        loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
        if (!loop_init_2) {
            int _e13 = arr.inner[_e8];
            if (_e13 > 2) {
                break;
            }
        }
        loop_init_2 = false;
        _e8 = i;
        int _e10 = i;
        i = as_type<int>(as_type<uint>(_e10) + as_type<uint>(1));
    }
    return;
}

void nested(
) {
    int a_2 = 0;
    bool outer = {};
    uint2 loop_bound_3 = uint2(4294967295u);
    bool loop_init_3 = true;
    while(true) {
        if (metal::all(loop_bound_3 == uint2(0u))) { break; }
        loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
        if (!loop_init_3) {
            if (outer) {
                break;
            }
        }
        loop_init_3 = false;
        int _e2 = a_2;
        outer = _e2 < 8;
        bool inner = {};
        uint2 loop_bound_4 = uint2(4294967295u);
        bool loop_init_4 = true;
        while(true) {
            if (metal::all(loop_bound_4 == uint2(0u))) { break; }
            loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
            if (!loop_init_4) {
                if (inner) {
                    break;
                }
            }
            loop_init_4 = false;
            int _e5 = a_2;
            inner = _e5 < 4;
            int _e8 = a_2;
            a_2 = as_type<int>(as_type<uint>(_e8) + as_type<uint>(1));
        }
    }
    return;
}

void dead_use(
) {
    int a_3 = 0;
    int v_1 = {};
    int w = {};
    uint2 loop_bound_5 = uint2(4294967295u);
    bool loop_init_5 = true;
    while(true) {
        if (metal::all(loop_bound_5 == uint2(0u))) { break; }
        loop_bound_5 -= uint2(loop_bound_5.y == 0u, 1u);
        if (!loop_init_5) {
            int _e10 = a_3;
            if (_e10 > 5) {
                int dead = as_type<int>(as_type<uint>(v_1) + as_type<uint>(w));
            }
            int _e14 = a_3;
            if (_e14 > 10) {
                break;
            }
        }
        loop_init_5 = false;
        int _e2 = a_3;
        v_1 = f(_e2);
        int _e4 = a_3;
        w = as_type<int>(as_type<uint>(_e4) * as_type<uint>(2));
        int _e7 = a_3;
        a_3 = as_type<int>(as_type<uint>(_e7) + as_type<uint>(1));
    }
    return;
}

void restricted_image_load(
    metal::texture2d<float, metal::access::sample> tex
) {
    int i_1 = 0;
    float val = {};
    uint2 loop_bound_6 = uint2(4294967295u);
    bool loop_init_6 = true;
    while(true) {
        if (metal::all(loop_bound_6 == uint2(0u))) { break; }
        loop_bound_6 -= uint2(loop_bound_6.y == 0u, 1u);
        if (!loop_init_6) {
            if (val > 0.0) {
                break;
            }
        }
        loop_init_6 = false;
        int _e3 = i_1;
        uint clamped_lod_e7 = metal::min(uint(0), tex.get_num_mip_levels() - 1);
        metal::float4 _e7 = tex.read(metal::min(metal::uint2(metal::int2(_e3, 0)), metal::uint2(tex.get_width(clamped_lod_e7), tex.get_height(clamped_lod_e7)) - 1), clamped_lod_e7);
        val = _e7.x;
        int _e9 = i_1;
        i_1 = as_type<int>(as_type<uint>(_e9) + as_type<uint>(1));
    }
    return;
}

uint one(
) {
    return 1u;
}

void call_result_as_index(
    device metal::float2 const& v0_
) {
    float v1_ = {};
    uint2 loop_bound_7 = uint2(4294967295u);
    bool loop_init_7 = true;
    while(true) {
        if (metal::all(loop_bound_7 == uint2(0u))) { break; }
        loop_bound_7 -= uint2(loop_bound_7.y == 0u, 1u);
        if (!loop_init_7) {
            if (v1_ > 0.0) {
                break;
            }
        }
        loop_init_7 = false;
        uint _e1 = one();
        v1_ = v0_[_e1];
    }
    return;
}

void break_if_uses_continuing(
    thread int& counter
) {
    uint2 loop_bound_8 = uint2(4294967295u);
    bool loop_init_8 = true;
    while(true) {
        if (metal::all(loop_bound_8 == uint2(0u))) { break; }
        loop_bound_8 -= uint2(loop_bound_8.y == 0u, 1u);
        if (!loop_init_8) {
            int seen = counter;
            int _e3 = counter;
            counter = as_type<int>(as_type<uint>(_e3) + as_type<uint>(1));
            if (seen > 3) {
                break;
            }
        }
        loop_init_8 = false;
    }
    return;
}

void name_reuse(
) {
    float a_4 = 0.0;
    int a_5 = {};
    float b = {};
    uint2 loop_bound_9 = uint2(4294967295u);
    bool loop_init_9 = true;
    while(true) {
        if (metal::all(loop_bound_9 == uint2(0u))) { break; }
        loop_bound_9 -= uint2(loop_bound_9.y == 0u, 1u);
        if (!loop_init_9) {
            int _e7 = a_5;
            if (_e7 == 2) {
                break;
            }
        }
        loop_init_9 = false;
        a_5 = 1;
        int _e4 = a_5;
        a_5 = as_type<int>(as_type<uint>(_e4) + as_type<uint>(1));
    }
    float _e10 = a_4;
    b = metal::cos(_e10);
    return;
}

void atomic_result(
    device metal::atomic_uint& atom
) {
    uint old = {};
    uint2 loop_bound_10 = uint2(4294967295u);
    bool loop_init_10 = true;
    while(true) {
        if (metal::all(loop_bound_10 == uint2(0u))) { break; }
        loop_bound_10 -= uint2(loop_bound_10.y == 0u, 1u);
        if (!loop_init_10) {
            if (old > 3u) {
                break;
            }
        }
        loop_init_10 = false;
        old = metal::atomic_fetch_add_explicit(&atom, 1u, metal::memory_order_relaxed);
    }
    return;
}

void atomic_exchange_result(
    device metal::atomic_uint& atom
) {
    _atomic_compare_exchange_result_Uint_4_ res = {};
    uint2 loop_bound_11 = uint2(4294967295u);
    bool loop_init_11 = true;
    while(true) {
        if (metal::all(loop_bound_11 == uint2(0u))) { break; }
        loop_bound_11 -= uint2(loop_bound_11.y == 0u, 1u);
        if (!loop_init_11) {
            if (res.exchanged) {
                break;
            }
        }
        loop_init_11 = false;
        res = naga_atomic_compare_exchange_weak_explicit(&atom, 4u, 0u);
    }
    return;
}

void atomic_load(
    device metal::atomic_uint& atom
) {
    uint seen_1 = {};
    uint2 loop_bound_12 = uint2(4294967295u);
    bool loop_init_12 = true;
    while(true) {
        if (metal::all(loop_bound_12 == uint2(0u))) { break; }
        loop_bound_12 -= uint2(loop_bound_12.y == 0u, 1u);
        if (!loop_init_12) {
            if (seen_1 > 3u) {
                break;
            }
        }
        loop_init_12 = false;
        seen_1 = metal::atomic_load_explicit(&atom, metal::memory_order_relaxed);
        metal::atomic_store_explicit(&atom, seen_1 + 1u, metal::memory_order_relaxed);
    }
    return;
}

void workgroup_uniform_load(
    threadgroup uint& wg
) {
    uint seen_2 = {};
    uint2 loop_bound_13 = uint2(4294967295u);
    bool loop_init_13 = true;
    while(true) {
        if (metal::all(loop_bound_13 == uint2(0u))) { break; }
        loop_bound_13 -= uint2(loop_bound_13.y == 0u, 1u);
        if (!loop_init_13) {
            if (seen_2 > 3u) {
                break;
            }
        }
        loop_init_13 = false;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        seen_2 = wg;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        uint _e3 = wg;
        wg = _e3 + 1u;
    }
    return;
}

void composites(
) {
    type_9 arr_1 = type_9 {{0, 1}};
    Pair pair = Pair {0, {0, 0, 0, 0}, metal::float2 {}};
    type_9 old_arr = {};
    Pair old_pair = {};
    uint2 loop_bound_14 = uint2(4294967295u);
    bool loop_init_14 = true;
    while(true) {
        if (metal::all(loop_bound_14 == uint2(0u))) { break; }
        loop_bound_14 -= uint2(loop_bound_14.y == 0u, 1u);
        if (!loop_init_14) {
            if (as_type<int>(as_type<uint>(old_arr.inner[1]) + as_type<uint>(old_pair.a)) > 4) {
                break;
            }
        }
        loop_init_14 = false;
        old_arr = arr_1;
        old_pair = pair;
        int _e11 = arr_1.inner[1];
        arr_1.inner[1] = as_type<int>(as_type<uint>(_e11) + as_type<uint>(1));
        int _e15 = pair.a;
        pair.a = as_type<int>(as_type<uint>(_e15) + as_type<uint>(1));
    }
    return;
}

kernel void main_(
  uint __local_invocation_index [[thread_index_in_threadgroup]]
, metal::texture2d<float, metal::access::sample> tex [[user(fake0)]]
, device metal::float2 const& v0_ [[user(fake0)]]
, device metal::atomic_uint& atom [[user(fake0)]]
, threadgroup uint& wg
) {
    int counter = 0;
    if (__local_invocation_index == 0u) {
        wg = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    named();
    call_result();
    through_pointer();
    nested();
    dead_use();
    restricted_image_load(tex);
    call_result_as_index(v0_);
    break_if_uses_continuing(counter);
    name_reuse();
    atomic_result(atom);
    atomic_exchange_result(atom);
    atomic_load(atom);
    workgroup_uniform_load(wg);
    composites();
    return;
}
