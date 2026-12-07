// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


kernel void main_(
  device float const& asdf [[user(fake0)]]
) {
    float local = {};
    float _e1 = asdf;
    local = _e1 + 9001.0;
    return;
}
