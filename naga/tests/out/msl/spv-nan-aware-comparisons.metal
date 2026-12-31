// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct type_4 {
    metal::uint4 inner[7];
};
struct B {
    float a;
    float b;
    char _pad2[8];
    metal::float4 va;
    metal::float4 vb;
    type_4 scalar_out;
    type_4 vector_out;
};

void main_1(
    device B& buf
) {
    float _e11 = buf.a;
    float _e13 = buf.b;
    metal::float4 _e15 = buf.va;
    metal::float4 _e17 = buf.vb;
    buf.scalar_out.inner[0u][0u] = !(((_e11 < _e13) | (_e11 > _e13))) ? 1u : 0u;
    buf.vector_out.inner[0u] = metal::select(metal::uint4(0u, 0u, 0u, 0u), metal::uint4(1u, 1u, 1u, 1u), !(((_e15 < _e17) | (_e15 > _e17))));
    buf.scalar_out.inner[1u][0u] = !((_e11 == _e13)) ? 1u : 0u;
    buf.vector_out.inner[1u] = metal::select(metal::uint4(0u, 0u, 0u, 0u), metal::uint4(1u, 1u, 1u, 1u), !((_e15 == _e17)));
    buf.scalar_out.inner[2u][0u] = !((_e11 >= _e13)) ? 1u : 0u;
    buf.vector_out.inner[2u] = metal::select(metal::uint4(0u, 0u, 0u, 0u), metal::uint4(1u, 1u, 1u, 1u), !((_e15 >= _e17)));
    buf.scalar_out.inner[3u][0u] = !((_e11 <= _e13)) ? 1u : 0u;
    buf.vector_out.inner[3u] = metal::select(metal::uint4(0u, 0u, 0u, 0u), metal::uint4(1u, 1u, 1u, 1u), !((_e15 <= _e17)));
    buf.scalar_out.inner[4u][0u] = !((_e11 > _e13)) ? 1u : 0u;
    buf.vector_out.inner[4u] = metal::select(metal::uint4(0u, 0u, 0u, 0u), metal::uint4(1u, 1u, 1u, 1u), !((_e15 > _e17)));
    buf.scalar_out.inner[5u][0u] = !((_e11 < _e13)) ? 1u : 0u;
    buf.vector_out.inner[5u] = metal::select(metal::uint4(0u, 0u, 0u, 0u), metal::uint4(1u, 1u, 1u, 1u), !((_e15 < _e17)));
    buf.scalar_out.inner[6u][0u] = ((_e11 < _e13) | (_e11 > _e13)) ? 1u : 0u;
    buf.vector_out.inner[6u] = metal::select(metal::uint4(0u, 0u, 0u, 0u), metal::uint4(1u, 1u, 1u, 1u), (_e15 < _e17) | (_e15 > _e17));
    return;
}

kernel void main_(
  device B& buf [[user(fake0)]]
) {
    main_1(buf);
}
