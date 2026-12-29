struct B {
    float a;
    float b;
    int _pad2_0;
    int _pad2_1;
    float4 va;
    float4 vb;
    uint4 scalar_out[7];
    uint4 vector_out[7];
};

RWByteAddressBuffer buf : register(u0);

void main_1()
{
    float _e11 = asfloat(buf.Load(0));
    float _e13 = asfloat(buf.Load(4));
    float4 _e15 = asfloat(buf.Load4(16));
    float4 _e17 = asfloat(buf.Load4(32));
    buf.Store(0u*4+0u*16+48, asuint((!(((_e11 < _e13) | (_e11 > _e13))) ? 1u : 0u)));
    buf.Store4(0u*16+160, asuint((!(((_e15 < _e17) | (_e15 > _e17))) ? uint4(1u, 1u, 1u, 1u) : uint4(0u, 0u, 0u, 0u))));
    buf.Store(0u*4+1u*16+48, asuint((!((_e11 == _e13)) ? 1u : 0u)));
    buf.Store4(1u*16+160, asuint((!((_e15 == _e17)) ? uint4(1u, 1u, 1u, 1u) : uint4(0u, 0u, 0u, 0u))));
    buf.Store(0u*4+2u*16+48, asuint((!((_e11 >= _e13)) ? 1u : 0u)));
    buf.Store4(2u*16+160, asuint((!((_e15 >= _e17)) ? uint4(1u, 1u, 1u, 1u) : uint4(0u, 0u, 0u, 0u))));
    buf.Store(0u*4+3u*16+48, asuint((!((_e11 <= _e13)) ? 1u : 0u)));
    buf.Store4(3u*16+160, asuint((!((_e15 <= _e17)) ? uint4(1u, 1u, 1u, 1u) : uint4(0u, 0u, 0u, 0u))));
    buf.Store(0u*4+4u*16+48, asuint((!((_e11 > _e13)) ? 1u : 0u)));
    buf.Store4(4u*16+160, asuint((!((_e15 > _e17)) ? uint4(1u, 1u, 1u, 1u) : uint4(0u, 0u, 0u, 0u))));
    buf.Store(0u*4+5u*16+48, asuint((!((_e11 < _e13)) ? 1u : 0u)));
    buf.Store4(5u*16+160, asuint((!((_e15 < _e17)) ? uint4(1u, 1u, 1u, 1u) : uint4(0u, 0u, 0u, 0u))));
    buf.Store(0u*4+6u*16+48, asuint((((_e11 < _e13) | (_e11 > _e13)) ? 1u : 0u)));
    buf.Store4(6u*16+160, asuint((((_e15 < _e17) | (_e15 > _e17)) ? uint4(1u, 1u, 1u, 1u) : uint4(0u, 0u, 0u, 0u))));
    return;
}

[numthreads(1, 1, 1)]
void main()
{
    main_1();
}
