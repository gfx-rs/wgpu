// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct type_1 {
    int inner[4];
};

kernel void main_(
  metal::texture2d<float, metal::access::sample> tex [[user(fake0)]]
, device metal::float2 const& v0_ [[user(fake0)]]
) {
    int counter = 0;
    int a = {};
    int a_1 = {};
    int x = {};
    int local = {};
    type_1 arr = {};
    int i = {};
    int a_2 = {};
    int a_3 = {};
    int x_1 = {};
    int local_1 = {};
    int i_1 = {};
    uint local_2 = {};
    float a_4 = {};
    int a_5 = {};
    float b = {};
    metal::uint2 loop_bound = metal::uint2(4294967295u);
    metal::uint2 loop_bound_1 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_2 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_3 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_4 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_5 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_6 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_7 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_8 = metal::uint2(4294967295u);
    metal::uint2 loop_bound_9 = metal::uint2(4294967295u);
    a = 0;
    bool _e15 = {};
    bool loop_init = true;
    while(true) {
        if (!loop_init) {
            if (_e15) {
                break;
            }
        }
        loop_init = false;
        {
            metal::uint2 _e3 = loop_bound;
            loop_bound = _e3 - metal::uint2((_e3.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e3 == metal::uint2(0u))) {
                break;
            }
        }
        int _e13 = a;
        _e15 = _e13 < 8;
        if (_e15) {
            int _e16 = a;
            a = as_type<int>(as_type<uint>(_e16) + as_type<uint>(1));
        }
    }
    a_1 = 0;
    x = int {};
    local = int {};
    int _e38 = {};
    bool loop_init_1 = true;
    while(true) {
        if (!loop_init_1) {
            if (_e38 > 10) {
                break;
            }
        }
        loop_init_1 = false;
        {
            metal::uint2 _e22 = loop_bound_1;
            loop_bound_1 = _e22 - metal::uint2((_e22.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e22 == metal::uint2(0u))) {
                break;
            }
        }
        int _e32 = a_1;
        x = _e32;
        int _e34 = x;
        local = as_type<int>(as_type<uint>(_e34) * as_type<uint>(2));
        _e38 = local;
        int _e39 = a_1;
        a_1 = as_type<int>(as_type<uint>(_e39) + as_type<uint>(1));
    }
    arr = type_1 {{0, 1, 2, 3}};
    i = 0;
    int _e63 = {};
    bool loop_init_2 = true;
    while(true) {
        if (!loop_init_2) {
            int _e68 = arr.inner[_e63];
            if (_e68 > 2) {
                break;
            }
        }
        loop_init_2 = false;
        {
            metal::uint2 _e52 = loop_bound_2;
            loop_bound_2 = _e52 - metal::uint2((_e52.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e52 == metal::uint2(0u))) {
                break;
            }
        }
        _e63 = i;
        int _e65 = i;
        i = as_type<int>(as_type<uint>(_e65) + as_type<uint>(1));
    }
    a_2 = 0;
    int _e84 = {};
    bool loop_init_3 = true;
    while(true) {
        if (!loop_init_3) {
            if (_e84 < 8) {
                break;
            }
        }
        loop_init_3 = false;
        {
            metal::uint2 _e74 = loop_bound_3;
            loop_bound_3 = _e74 - metal::uint2((_e74.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e74 == metal::uint2(0u))) {
                break;
            }
        }
        _e84 = a_2;
        loop_bound_4 = metal::uint2(4294967295u);
        int _e101 = {};
        bool loop_init_4 = true;
        while(true) {
            if (!loop_init_4) {
                if (_e101 < 4) {
                    break;
                }
            }
            loop_init_4 = false;
            {
                metal::uint2 _e92 = loop_bound_4;
                loop_bound_4 = _e92 - metal::uint2((_e92.y == 0u) ? 1u : 0u, 1u);
                if (metal::all(_e92 == metal::uint2(0u))) {
                    break;
                }
            }
            _e101 = a_2;
            int _e104 = a_2;
            a_2 = as_type<int>(as_type<uint>(_e104) + as_type<uint>(1));
        }
    }
    a_3 = 0;
    x_1 = int {};
    local_1 = int {};
    bool loop_init_5 = true;
    while(true) {
        if (!loop_init_5) {
            int _e128 = a_3;
            if (_e128 > 5) {
            }
            int _e131 = a_3;
            if (_e131 > 10) {
                break;
            }
        }
        loop_init_5 = false;
        {
            metal::uint2 _e110 = loop_bound_5;
            loop_bound_5 = _e110 - metal::uint2((_e110.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e110 == metal::uint2(0u))) {
                break;
            }
        }
        int _e120 = a_3;
        x_1 = _e120;
        int _e122 = x_1;
        local_1 = as_type<int>(as_type<uint>(_e122) * as_type<uint>(2));
        int _e125 = a_3;
        a_3 = as_type<int>(as_type<uint>(_e125) + as_type<uint>(1));
    }
    i_1 = 0;
    metal::float4 _e152 = {};
    bool loop_init_6 = true;
    while(true) {
        if (!loop_init_6) {
            if (_e152.x > 0.0) {
                break;
            }
        }
        loop_init_6 = false;
        {
            metal::uint2 _e137 = loop_bound_6;
            loop_bound_6 = _e137 - metal::uint2((_e137.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e137 == metal::uint2(0u))) {
                break;
            }
        }
        int _e147 = i_1;
        uint clamped_lod_e152 = metal::min(uint(0), tex.get_num_mip_levels() - 1);
        _e152 = tex.read(metal::min(metal::uint2(metal::int2(_e147, 0)), metal::uint2(tex.get_width(clamped_lod_e152), tex.get_height(clamped_lod_e152)) - 1), clamped_lod_e152);
        int _e154 = i_1;
        i_1 = as_type<int>(as_type<uint>(_e154) + as_type<uint>(1));
    }
    local_2 = uint {};
    float _e175 = {};
    bool loop_init_7 = true;
    while(true) {
        if (!loop_init_7) {
            if (_e175 > 0.0) {
                break;
            }
        }
        loop_init_7 = false;
        {
            metal::uint2 _e162 = loop_bound_7;
            loop_bound_7 = _e162 - metal::uint2((_e162.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e162 == metal::uint2(0u))) {
                break;
            }
        }
        local_2 = 1u;
        uint _e172 = local_2;
        _e175 = v0_[_e172];
    }
    bool loop_init_8 = true;
    while(true) {
        if (!loop_init_8) {
            int _e191 = counter;
            int _e193 = counter;
            counter = as_type<int>(as_type<uint>(_e193) + as_type<uint>(1));
            if (_e191 > 3) {
                break;
            }
        }
        loop_init_8 = false;
        {
            metal::uint2 _e181 = loop_bound_8;
            loop_bound_8 = _e181 - metal::uint2((_e181.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e181 == metal::uint2(0u))) {
                break;
            }
        }
    }
    a_4 = 0.0;
    a_5 = int {};
    b = float {};
    bool loop_init_9 = true;
    while(true) {
        if (!loop_init_9) {
            int _e214 = a_5;
            if (_e214 == 2) {
                break;
            }
        }
        loop_init_9 = false;
        {
            metal::uint2 _e201 = loop_bound_9;
            loop_bound_9 = _e201 - metal::uint2((_e201.y == 0u) ? 1u : 0u, 1u);
            if (metal::all(_e201 == metal::uint2(0u))) {
                break;
            }
        }
        a_5 = 1;
        int _e211 = a_5;
        a_5 = as_type<int>(as_type<uint>(_e211) + as_type<uint>(1));
    }
    float _e218 = a_4;
    b = metal::cos(_e218);
    return;
}
