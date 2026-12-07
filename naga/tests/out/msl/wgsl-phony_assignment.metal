// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


struct main_Input {
};
kernel void main_(
  metal::uint3 id [[thread_position_in_grid]]
, constant float& binding [[user(fake0)]]
) {
    int local = {};
    int local_1 = {};
    float phony = binding;
    float phony_1 = binding;
    local = 5;
    int phony_2 = local;
    local_1 = 5;
    int b = local_1;
    float phony_3 = binding;
    return;
}
