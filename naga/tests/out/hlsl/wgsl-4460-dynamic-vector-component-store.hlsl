struct S {
    float3 v;
    int _end_pad_0;
};

static uint4 p = (uint4)0;
groupshared uint4 w;
RWByteAddressBuffer out_ : register(u0);

void store_component(inout bool4 v_1, int i)
{
    v_1 = (min(uint(i), 3u).xxxx == uint4(0u, 1u, 2u, 3u)) ? (true).xxxx : v_1;
    return;
}

[numthreads(1, 1, 1)]
void main(uint3 id : SV_GroupID, uint local_invocation_index : SV_GroupIndex)
{
    if (local_invocation_index == 0) {
        w = (uint4)0;
    }
    GroupMemoryBarrierWithGroupSync();
    float4 v = (float4)0;
    uint j = (uint)0;
    S s = (S)0;
    int2 a[2] = (int2[2])0;
    float4x4 m = (float4x4)0;
    bool4 b = (bool4)0;

    uint i_1 = id.x;
    v = (min(uint(i_1), 3u).xxxx == uint4(0u, 1u, 2u, 3u)) ? (1.0).xxxx : v;
    float _e6 = v[min(uint(i_1), 3u)];
    v = (min(uint(i_1), 3u).xxxx == uint4(0u, 1u, 2u, 3u)) ? ((_e6 + 2.0)).xxxx : v;
    j = i_1;
    uint2 loop_bound = uint2(4294967295u, 4294967295u);
    bool loop_init = true;
    while(true) {
        if (all(loop_bound == uint2(0u, 0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e18 = j;
            j = (_e18 + 1u);
        }
        loop_init = false;
        uint _e10 = j;
        if ((_e10 < id.y)) {
        } else {
            break;
        }
        {
            uint _e13 = j;
            uint _e15 = j;
            v = (min(uint(_e13), 3u).xxxx == uint4(0u, 1u, 2u, 3u)) ? (float(_e15)).xxxx : v;
        }
    }
    float _e24 = v[min(uint(i_1), 3u)];
    s.v = (min(uint(i_1), 2u).xxx == uint3(0u, 1u, 2u)) ? (_e24).xxx : s.v;
    a[min(uint(id.y), 1u)] = (min(uint(i_1), 1u).xx == uint2(0u, 1u)) ? (int(3)).xx : a[min(uint(id.y), 1u)];
    m[1] = (min(uint(i_1), 3u).xxxx == uint4(0u, 1u, 2u, 3u)) ? (4.0).xxxx : m[1];
    store_component(b, int(i_1));
    p = (min(uint(i_1), 3u).xxxx == uint4(0u, 1u, 2u, 3u)) ? (5u).xxxx : p;
    v.z = 6.0;
    w[min(uint(i_1), 3u)] = 7u;
    float _e47 = v[min(uint(i_1), 3u)];
    float _e50 = s.v[min(uint(i_1), 2u)];
    float _e54 = m[1][min(uint(i_1), 3u)];
    int _e59 = a[min(uint(id.y), 1u)][min(uint(i_1), 1u)];
    bool _e63 = b[min(uint(i_1), 3u)];
    uint _e68 = p[min(uint(i_1), 3u)];
    uint _e73 = w[min(uint(i_1), 3u)];
    out_.Store(i_1*4, asuint(((((((_e47 + _e50) + _e54) + float(_e59)) + float(_e63)) + float(_e68)) + float(_e73))));
    return;
}
