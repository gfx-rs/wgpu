// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size2;
};

struct type_3 {
    struct { float inner; char _pad[12]; } inner[3];
};
struct type_4 {
    type_3 inner[2];
};
typedef struct { uint inner; char _pad[12]; } type_5[1];
struct Input {
    type_4 nested;
    float last;
};
struct Output {
    type_3 constructed;
    type_5 runtime;
};

void main_1(
    thread metal::uint3& global,
    constant Input& input,
    device Output& output,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e6 = global[0u];
    float _e10 = input.nested.inner[1u].inner[_e6].inner;
    float _e12 = input.last;
    type_3 _e15 = input.nested.inner[0u];
    output.constructed = type_3 {{{_e10, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}, {_e12, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}, {_e15.inner[2].inner, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}}};
    output.runtime[_e6].inner = 1 + (_buffer_sizes.size2 - 48 - 4) / 16;
    return;
}

struct main_Input {
};
kernel void main_(
  metal::uint3 param [[thread_position_in_grid]]
, constant Input& input [[user(fake0)]]
, device Output& output [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    metal::uint3 global = {};
    global = param;
    main_1(global, input, output, _buffer_sizes);
}
