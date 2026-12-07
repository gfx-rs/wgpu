// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct type_4 {
    float inner[4];
};

kernel void main_(
) {
    int local = {};
    uint local_1 = {};
    float local_2 = {};
    float local_3 = {};
    metal::float2 local_4 = {};
    type_4 local_5 = {};
    float local_6 = {};
    metal::float2 local_7 = {};
    local = 1;
    local_1 = 1u;
    local_2 = 1.0;
    local_3 = 1.0;
    local_4 = metal::float2(1.0);
    local_5 = type_4 {{1.0, 1.0, 1.0, 1.0}};
    local_6 = 1.0;
    local_7 = metal::float2(1.0);
    return;
}
