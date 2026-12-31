Texture2D<float4> textures[4] : register(t0);
RWByteAddressBuffer sum : register(u10);

int2 ZeroValueint2() {
    return (int2)0;
}

[numthreads(1, 1, 1)]
void main()
{
    int i = int(0);

    int _e3 = (int)0;
    uint2 loop_bound = uint2(4294967295u, 4294967295u);
    bool loop_init = true;
    while(true) {
        if (all(loop_bound == uint2(0u, 0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            float _e9 = asfloat(sum.Load(0));
            float4 _e12 = textures[NonUniformResourceIndex(_e3)].Load(int3(ZeroValueint2(), int(0)));
            sum.Store(0, asuint((_e9 + _e12.x)));
            int _e15 = i;
            if ((_e15 == int(4))) {
                break;
            }
        }
        loop_init = false;
        _e3 = i;
        Texture2D<float4> tex = textures[NonUniformResourceIndex(_e3)];
        int _e5 = i;
        i = asint(asuint(_e5) + asuint(int(1)));
    }
    return;
}
