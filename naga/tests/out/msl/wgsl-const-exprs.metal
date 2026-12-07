// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct type_6 {
    float inner[2];
};
struct type_9 {
    int inner[9];
};
constant uint TWO = 2u;
constant int THREE = 3;
constant bool TRUE = true;
constant bool FALSE = false;
constant int FOUR = 4;
constant int TEXTURE_KIND_REGULAR = 0;
constant int TEXTURE_KIND_WARP = 1;
constant int TEXTURE_KIND_SKY = 2;
constant int FOUR_ALIAS = 4;
constant int TEST_CONSTANT_ADDITION = 8;
constant int TEST_CONSTANT_ALIAS_ADDITION = 8;
constant float PI = 3.141;
constant float phi_sun = 6.282;
constant metal::float4 DIV = metal::float4(0.44444445, 0.0, 0.0, 0.0);
constant metal::float2 add_vec = metal::float2(4.0, 5.0);
constant metal::bool2 compare_vec = metal::bool2(true, false);

kernel void main_(
) {
    metal::int4 out = {};
    int out_1 = {};
    int out_2 = {};
    int w = {};
    int x = {};
    int y = {};
    int z = {};
    metal::int4 out_3 = {};
    metal::int4 out_4 = {};
    metal::int4 out_5 = {};
    int texture_kind = {};
    uint local = {};
    bool local_1 = {};
    metal::float4 x_1 = {};
    type_6 arr = {};
    metal::int3 a = {};
    metal::int3 b = {};
    metal::int3 c = {};
    bool scalar_any_false = {};
    bool scalar_any_true = {};
    bool scalar_all_false = {};
    bool scalar_all_true = {};
    bool vec_any_false = {};
    bool vec_any_true = {};
    bool vec_all_false = {};
    bool vec_all_true = {};
    int signed_four = {};
    uint unsigned_four = {};
    int signed_twelve = {};
    uint unsigned_twelve = {};
    int signed_seventy = {};
    uint unsigned_seventy = {};
    int minus_four = {};
    type_6 arr_1 = {};
    uint i = {};
    float a_1 = {};
    uint b_1 = {};
    int c_1 = {};
    int d = {};
    out = metal::int4(4, 3, 2, 1);
    out_1 = 2;
    out_2 = 6;
    w = 30;
    x = int {};
    y = int {};
    z = 70;
    out_3 = metal::int4 {};
    int _e14 = w;
    x = _e14;
    int _e16 = x;
    y = _e16;
    int _e20 = w;
    int _e21 = x;
    int _e22 = y;
    int _e23 = z;
    out_3 = metal::int4(_e20, _e21, _e22, _e23);
    out_4 = metal::int4(-4, -4, -4, -4);
    out_5 = metal::int4(-4, -4, -4, -4);
    texture_kind = 1;
    int _e47 = texture_kind;
    switch(0) {
        default: {
            local_1 = false;
            switch(_e47) {
                case 0: {
                    local = 10u;
                    local_1 = true;
                    break;
                }
                case 1: {
                    local = 20u;
                    local_1 = true;
                    break;
                }
                case 2: {
                    local = 30u;
                    local_1 = true;
                    break;
                }
                default: {
                    local = 0u;
                    local_1 = true;
                    break;
                }
            }
            bool _e56 = local_1;
            if (_e56) {
                break;
            }
            break;
        }
    }
    x_1 = metal::float4(2.0, 1.0, 1.0, 1.0);
    arr = type_6 {};
    a = metal::int3(1, 1, 1);
    b = metal::int3(0, 1, 2);
    c = metal::int3(1, 0, 2);
    scalar_any_false = false;
    scalar_any_true = true;
    scalar_all_false = false;
    scalar_all_true = true;
    vec_any_false = false;
    vec_any_true = true;
    vec_all_false = false;
    vec_all_true = true;
    signed_four = 4;
    unsigned_four = 4u;
    signed_twelve = 12;
    unsigned_twelve = 12u;
    signed_seventy = 70;
    unsigned_seventy = 70u;
    minus_four = -4;
    arr_1 = type_6 {};
    i = 1u;
    uint _e112 = i;
    a_1 = 1.0;
    b_1 = 1u;
    c_1 = int {};
    d = int {};
    c_1 = type_9 {{1, 2, 3, 4, 5, 6, 7, 8, 9}}.inner[_e112];
    d = metal::int4(1, 2, 3, 4)[_e112];
    return;
}
