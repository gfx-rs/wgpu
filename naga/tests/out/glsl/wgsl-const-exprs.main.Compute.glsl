#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 2, local_size_y = 3, local_size_z = 1) in;

const uint TWO = 2u;
const int THREE = 3;
const bool TRUE = true;
const bool FALSE = false;
const int FOUR = 4;
const int TEXTURE_KIND_REGULAR = 0;
const int TEXTURE_KIND_WARP = 1;
const int TEXTURE_KIND_SKY = 2;
const int FOUR_ALIAS = 4;
const int TEST_CONSTANT_ADDITION = 8;
const int TEST_CONSTANT_ALIAS_ADDITION = 8;
const float PI = 3.141;
const float phi_sun = 6.282;
const vec4 DIV = vec4(0.44444445, 0.0, 0.0, 0.0);
const vec2 add_vec = vec2(4.0, 5.0);
const bvec2 compare_vec = bvec2(true, false);


void main() {
    ivec4 out_ = ivec4(0);
    int out_1 = 0;
    int out_2 = 0;
    int w = 0;
    int x = 0;
    int y = 0;
    int z = 0;
    ivec4 out_3 = ivec4(0);
    ivec4 out_4 = ivec4(0);
    ivec4 out_5 = ivec4(0);
    int texture_kind = 0;
    uint local = 0u;
    bool local_1 = false;
    vec4 x_1 = vec4(0.0);
    float arr[2] = float[2](0.0, 0.0);
    ivec3 a = ivec3(0);
    ivec3 b = ivec3(0);
    ivec3 c = ivec3(0);
    bool scalar_any_false = false;
    bool scalar_any_true = false;
    bool scalar_all_false = false;
    bool scalar_all_true = false;
    bool vec_any_false = false;
    bool vec_any_true = false;
    bool vec_all_false = false;
    bool vec_all_true = false;
    int signed_four = 0;
    uint unsigned_four = 0u;
    int signed_twelve = 0;
    uint unsigned_twelve = 0u;
    int signed_seventy = 0;
    uint unsigned_seventy = 0u;
    int minus_four = 0;
    float arr_1[2] = float[2](0.0, 0.0);
    uint i = 0u;
    float a_1 = 0.0;
    uint b_1 = 0u;
    int c_1 = 0;
    int d = 0;
    out_ = ivec4(4, 3, 2, 1);
    out_1 = 2;
    out_2 = 6;
    w = 30;
    x = 0;
    y = 0;
    z = 70;
    out_3 = ivec4(0);
    int _e14 = w;
    x = _e14;
    int _e16 = x;
    y = _e16;
    int _e20 = w;
    int _e21 = x;
    int _e22 = y;
    int _e23 = z;
    out_3 = ivec4(_e20, _e21, _e22, _e23);
    out_4 = ivec4(-4, -4, -4, -4);
    out_5 = ivec4(-4, -4, -4, -4);
    texture_kind = 1;
    int _e47 = texture_kind;
    do {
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
    } while(false);
    x_1 = vec4(2.0, 1.0, 1.0, 1.0);
    arr = float[2](0.0, 0.0);
    a = ivec3(1, 1, 1);
    b = ivec3(0, 1, 2);
    c = ivec3(1, 0, 2);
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
    arr_1 = float[2](0.0, 0.0);
    i = 1u;
    uint _e112 = i;
    a_1 = 1.0;
    b_1 = 1u;
    c_1 = 0;
    d = 0;
    c_1 = int[9](1, 2, 3, 4, 5, 6, 7, 8, 9)[_e112];
    d = ivec4(1, 2, 3, 4)[_e112];
    return;
}

