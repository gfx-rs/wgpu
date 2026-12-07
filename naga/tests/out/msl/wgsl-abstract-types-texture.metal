// language: metal1.2
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


fragment void main_(
  metal::texture2d<float, metal::access::read_write> st [[user(fake0)]]
) {
    st.write(metal::float4(2.0, 3.0, 4.0, 5.0), metal::uint2(metal::int2(0, 1)));
    return;
}
