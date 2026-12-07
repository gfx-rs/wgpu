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

struct type_1 {
    int inner[4];
};
struct type_5 {
    metal::int2 inner[4];
};
struct type_6 {
    metal::float2x2 inner[4];
};
struct type_7 {
    type_1 inner[4];
};
struct type_8 {
    type_7 inner[4];
};

kernel void main_(
) {
    type_5 vec_ = {};
    type_6 mat = {};
    type_1 arr1d = {};
    type_7 arr2d = {};
    type_8 arr3d = {};
    uint i = {};
    type_1 arr = {};
    uint i_1 = {};
    uint i_2 = {};
    uint i_3 = {};
    uint j = {};
    uint i_4 = {};
    uint j_1 = {};
    uint i_5 = {};
    type_1 a = {};
    uint i_6 = {};
    type_1 b = {};
    uint i_7 = {};
    i = 1u;
    arr = type_1 {{1, 2, 3, 4}};
    i_1 = 1u;
    i_2 = 1u;
    i_3 = 1u;
    j = 2u;
    i_4 = 1u;
    j_1 = 2u;
    i_5 = 1u;
    a = type_1 {{1, 2, 3, 4}};
    type_1 _e30 = a;
    i_6 = 5u;
    b = type_1 {};
    b = _e30;
    i_7 = 1u;
    return;
}
