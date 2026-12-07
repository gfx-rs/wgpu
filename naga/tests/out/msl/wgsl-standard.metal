// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


struct derivativesInput {
};
struct derivativesOutput {
    metal::float4 member [[color(0)]];
};
fragment derivativesOutput derivatives(
  metal::float4 foo [[position]]
) {
    metal::float4 x = {};
    metal::float4 y = {};
    metal::float4 z = {};
    bool local = {};
    metal::float4 _e1 = metal::dfdx(foo);
    x = _e1;
    metal::float4 _e2 = metal::dfdy(foo);
    y = _e2;
    metal::float4 _e3 = metal::fwidth(foo);
    z = _e3;
    metal::float4 _e4 = metal::dfdx(foo);
    x = _e4;
    metal::float4 _e5 = metal::dfdy(foo);
    y = _e5;
    metal::float4 _e6 = metal::fwidth(foo);
    z = _e6;
    metal::float4 _e7 = metal::dfdx(foo);
    x = _e7;
    metal::float4 _e8 = metal::dfdy(foo);
    y = _e8;
    metal::float4 _e9 = metal::fwidth(foo);
    z = _e9;
    local = true;
    bool a = local;
    metal::float4 _e15 = x;
    metal::float4 _e16 = y;
    metal::float4 _e18 = z;
    return derivativesOutput { (_e15 + _e16) * _e18 };
}
