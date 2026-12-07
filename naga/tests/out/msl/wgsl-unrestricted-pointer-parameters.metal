// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size1;
    uint size2;
};

struct type_1 {
    uint inner[4];
};
struct S {
    uint a;
    type_1 b;
};
typedef uint type_2[1];
typedef float type_4[1];
struct type_7 {
    uint inner[64];
};
struct type_10 {
    uint inner[2];
};

struct main_Input {
};
kernel void main_(
  uint index [[thread_index_in_threadgroup]]
, device S& buf [[user(fake0)]]
, device type_2& arr [[user(fake0)]]
, threadgroup type_7& wg
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    type_1 private_arr = {};
    type_10 local = type_10 {};
    uint i = 0u;
    uint whole = 3u;
    uint v = {};
    uint v_1 = {};
    uint v_2 = {};
    uint local_1 = {};
    uint v_3 = {};
    uint local_2 = {};
    uint needle = {};
    int i_1 = {};
    int local_3 = {};
    bool local_4 = {};
    uint local_5 = {};
    bool local_6 = {};
    uint count = {};
    uint count_1 = {};
    bool c = {};
    uint local_7 = {};
    metal::uint2 loop_bound = metal::uint2(4294967295u);
    metal::uint2 loop_bound_1 = metal::uint2(4294967295u);
    uint zero_init_index = {};
    zero_init_index = index;
    while(true) {
        uint _e2 = zero_init_index;
        if (_e2 >= 64u) {
            break;
        }
        wg.inner[_e2] = 0u;
        zero_init_index = _e2 + 1u;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    v = index;
    uint _e11 = v;
    buf.a = _e11;
    v_1 = 1u;
    uint _e16 = v_1;
    arr[index] = _e16;
    v_2 = 2u;
    uint _e21 = v_2;
    uint _e22 = buf.b.inner[1];
    buf.b.inner[1] = _e22 + _e21;
    local_1 = _e22;
    uint _e25 = local_1;
    v_3 = 3u;
    uint _e30 = v_3;
    uint _e31 = buf.b.inner[2];
    buf.b.inner[2] = _e31 + _e30;
    local_2 = _e31;
    uint _e34 = local_2;
    uint x = _e25 + _e34;
    arr[0] = x;
    needle = index;
    uint _e41 = needle;
    switch(0) {
        default: {
            i_1 = 0;
            local_4 = false;
            bool loop_init = true;
            while(true) {
                if (!loop_init) {
                    int _e65 = i_1;
                    i_1 = as_type<int>(as_type<uint>(_e65) + as_type<uint>(1));
                }
                loop_init = false;
                {
                    metal::uint2 _e45 = loop_bound;
                    loop_bound = _e45 - metal::uint2((_e45.y == 0u) ? 1u : 0u, 1u);
                    if (metal::all(_e45 == metal::uint2(0u))) {
                        break;
                    }
                }
                int _e55 = i_1;
                if (_e55 < 64) {
                } else {
                    break;
                }
                {
                    int _e59 = i_1;
                    uint _e61 = wg.inner[_e59];
                    if (_e61 == _e41) {
                        int _e63 = i_1;
                        local_3 = _e63;
                        local_4 = true;
                        break;
                    }
                }
            }
            bool _e68 = local_4;
            if (_e68) {
                break;
            }
            local_3 = -1;
            break;
        }
    }
    int _e70 = local_3;
    arr[1] = static_cast<uint>(_e70);
    switch(0) {
        default: {
            local_6 = false;
            uint _e76 = arr[3];
            switch(_e76) {
                case 0u: {
                    local_5 = 10u;
                    local_6 = true;
                    break;
                }
                case 1u: {
                    arr[3] = 2u;
                    break;
                }
                default: {
                    local_5 = 30u;
                    local_6 = true;
                    break;
                }
            }
            bool _e78 = local_6;
            if (_e78) {
                break;
            }
            local_5 = 20u;
            break;
        }
    }
    uint _e80 = local_5;
    arr[2] = _e80;
    bool loop_init_1 = true;
    while(true) {
        if (!loop_init_1) {
            uint _e115 = i;
            i = _e115 + 1u;
        }
        loop_init_1 = false;
        {
            metal::uint2 _e84 = loop_bound_1;
            loop_bound_1 = _e84 - metal::uint2((_e84.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e84 == metal::uint2(0u))) {
                break;
            }
        }
        uint _e94 = i;
        if (_e94 < 2u) {
        } else {
            break;
        }
        {
            uint _e98 = i;
            count = uint {};
            count_1 = uint {};
            count = 1u;
            uint _e101 = local.inner[_e98];
            uint _e102 = count;
            local.inner[_e98] = _e101 + _e102;
            uint _e104 = count;
            count = _e104 + 1u;
            count_1 = 1u;
            uint _e108 = local.inner[_e98];
            uint _e109 = count_1;
            local.inner[_e98] = _e108 + _e109;
            uint _e111 = count_1;
            count_1 = _e111 + 1u;
        }
    }
    private_arr.inner[1] = 7u;
    c = index == 0u;
    bool _e124 = c;
    switch(0) {
        default: {
            if (_e124) {
                break;
            }
            arr[4] = 5u;
            break;
        }
    }
    uint _e128 = local.inner[0];
    uint _e131 = private_arr.inner[1];
    uint _e134 = whole;
    local_7 = _e134;
    uint _e136 = local_7;
    arr[5] = (_e128 + _e131) + _e136;
    return;
}


struct fragInput {
    metal::float2 uv [[user(loc0), center_perspective]];
};
struct fragOutput {
    metal::float4 member_1 [[color(0)]];
};
fragment fragOutput frag(
  fragInput varyings_1 [[stage_in]]
, device type_4 const& lut [[user(fake0)]]
, metal::texture2d<float, metal::access::sample> t [[user(fake0)]]
, metal::sampler s [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    const auto uv = varyings_1.uv;
    uint i_2 = {};
    float local_8 = {};
    bool local_9 = {};
    metal::uint2 loop_bound_2 = metal::uint2(4294967295u);
    switch(0) {
        default: {
            i_2 = 0u;
            local_9 = false;
            bool loop_init_2 = true;
            while(true) {
                if (!loop_init_2) {
                    uint _e26 = i_2;
                    i_2 = _e26 + 1u;
                }
                loop_init_2 = false;
                {
                    metal::uint2 _e3 = loop_bound_2;
                    loop_bound_2 = _e3 - metal::uint2((_e3.y == 0u) ? 1u : 0u, 1u);
                    if (metal::all(_e3 == metal::uint2(0u))) {
                        break;
                    }
                }
                uint _e14 = i_2;
                if (_e14 < (1 + (_buffer_sizes.size2 - 0 - 4) / 4)) {
                } else {
                    break;
                }
                {
                    uint _e17 = i_2;
                    float _e19 = lut[_e17];
                    if (_e19 > 0.0) {
                        uint _e22 = i_2;
                        float _e24 = lut[_e22];
                        local_8 = _e24;
                        local_9 = true;
                        break;
                    }
                }
            }
            bool _e29 = local_9;
            if (_e29) {
                break;
            }
            local_8 = 0.0;
            break;
        }
    }
    float v_4 = local_8;
    metal::float4 _e35 = t.sample(s, uv);
    return fragOutput { _e35 * v_4 };
}
