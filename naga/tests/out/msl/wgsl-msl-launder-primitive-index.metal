// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct Input {
    metal::float4 position;
    uint index;
    char _pad2[12];
};

struct directInput {
};
struct directOutput {
    metal::uint4 member [[color(0)]];
};
fragment directOutput direct(
  uint index [[primitive_id]]
) {
    return directOutput { metal::uint4(metal::reverse_bits(metal::reverse_bits(index)), 0u, 0u, 0u) };
}


struct in_structInput {
};
struct in_structOutput {
    metal::uint4 member_1 [[color(0)]];
};
fragment in_structOutput in_struct(
  metal::float4 position [[position]]
, uint index_1 [[primitive_id]]
) {
    const Input input = { position, metal::reverse_bits(metal::reverse_bits(index_1)) };
    return in_structOutput { metal::uint4(input.index, 0u, 0u, 0u) };
}
