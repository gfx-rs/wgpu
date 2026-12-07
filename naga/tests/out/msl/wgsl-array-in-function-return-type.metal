// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct type_1 {
    float inner[2];
};
struct type_2 {
    type_1 inner[3];
};

struct main_Output {
    metal::float4 member [[color(0)]];
};
fragment main_Output main_(
) {
    type_1 local = {};
    type_1 local_1 = {};
    type_1 local_2 = {};
    type_2 local_3 = {};
    local = type_1 {};
    local_1 = type_1 {};
    local_2 = type_1 {};
    local = type_1 {{1.0, 2.0}};
    type_1 _e4 = local;
    local_1 = type_1 {{1.0, 2.0}};
    type_1 _e9 = local_1;
    local_2 = type_1 {{1.0, 2.0}};
    type_1 _e14 = local_2;
    local_3 = type_2 {{_e4, _e9, _e14}};
    type_2 a = local_3;
    return main_Output { metal::float4(a.inner[0].inner[0], a.inner[0].inner[1], 0.0, 1.0) };
}
