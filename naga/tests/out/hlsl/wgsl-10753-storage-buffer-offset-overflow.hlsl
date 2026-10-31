struct S {
    uint a;
    uint b;
    uint c;
};

RWByteAddressBuffer buf : register(u0);
RWByteAddressBuffer structs : register(u1);

[numthreads(1, 1, 1)]
void main()
{
    uint _e4 = asuint(buf.Load(0));
    buf.Store(4294967264, asuint(_e4));
    uint _e9 = asuint(buf.Load(4294967264));
    buf.Store(0, asuint(_e9));
    structs.Store(4294967264, asuint(1u));
    uint _e19 = asuint(structs.Load(4294967264));
    buf.Store(0, asuint(_e19));
    return;
}
