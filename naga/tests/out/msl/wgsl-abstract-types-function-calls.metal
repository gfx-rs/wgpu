// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct type_7 {
    float inner[2];
};
struct type_8 {
    int inner[2];
};
struct type_9 {
    uint inner[2];
};

kernel void main_(
) {
    float a = {};
    float a_1 = {};
    int a_2 = {};
    uint a_3 = {};
    float a_4 = {};
    float a_5 = {};
    int a_6 = {};
    uint a_7 = {};
    metal::float2 a_8 = {};
    metal::float2 a_9 = {};
    metal::int2 a_10 = {};
    metal::uint2 a_11 = {};
    metal::float2 a_12 = {};
    metal::float2 a_13 = {};
    metal::int2 a_14 = {};
    metal::uint2 a_15 = {};
    metal::float2x2 a_16 = {};
    metal::float2x2 a_17 = {};
    metal::float2x2 a_18 = {};
    type_7 a_19 = {};
    type_7 a_20 = {};
    type_8 a_21 = {};
    type_9 a_22 = {};
    type_7 a_23 = {};
    type_7 a_24 = {};
    type_8 a_25 = {};
    type_9 a_26 = {};
    float a_27 = {};
    int b = {};
    float a_28 = {};
    int b_1 = {};
    float a_29 = {};
    int b_2 = {};
    float a_30 = {};
    int b_3 = {};
    a = 0.0;
    a_1 = 0.0;
    a_2 = 0;
    a_3 = 0u;
    a_4 = 0.0;
    a_5 = 0.0;
    a_6 = 0;
    a_7 = 0u;
    a_8 = metal::float2(0.0);
    a_9 = metal::float2(0.0);
    a_10 = metal::int2(0);
    a_11 = metal::uint2(0u);
    a_12 = metal::float2(0.0);
    a_13 = metal::float2(0.0);
    a_14 = metal::int2(0);
    a_15 = metal::uint2(0u);
    a_16 = metal::float2x2(metal::float2(0.0), metal::float2(0.0));
    a_17 = metal::float2x2(metal::float2(0.0), metal::float2(0.0));
    a_18 = metal::float2x2(metal::float2(0.0), metal::float2(0.0));
    a_19 = type_7 {{0.0, 0.0}};
    a_20 = type_7 {{0.0, 0.0}};
    a_21 = type_8 {{0, 0}};
    a_22 = type_9 {{0u, 0u}};
    a_23 = type_7 {{0.0, 0.0}};
    a_24 = type_7 {{0.0, 0.0}};
    a_25 = type_8 {{0, 0}};
    a_26 = type_9 {{0u, 0u}};
    a_27 = 0.0;
    b = 0;
    a_28 = 0.0;
    b_1 = 0;
    a_29 = 0.0;
    b_2 = 0;
    a_30 = 0.0;
    b_3 = 0;
    return;
}
