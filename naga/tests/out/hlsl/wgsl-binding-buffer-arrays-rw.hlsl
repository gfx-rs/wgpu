struct Params {
    uint scale;
    uint bias;
    int _pad2_0;
    int _pad2_1;
    uint4 offsets;
};

struct UniformIndex {
    uint index;
};

struct _atomic_compare_exchange_result_Uint_4_ {
    uint old_value;
    bool exchanged;
};

ByteAddressBuffer inputs[4] : register(t0);
RWByteAddressBuffer outputs[3] : register(u0);
ConstantBuffer<Params> params[4] : register(b0);
cbuffer uni : register(b0, space1) { UniformIndex uni; }

uint naga_mod(uint lhs, uint rhs) {
    return lhs % (rhs == 0u ? 1u : rhs);
}

uint NagaBufferLength(ByteAddressBuffer buffer)
{
    uint ret;
    buffer.GetDimensions(ret);
    return ret;
}

uint NagaBufferLengthRW(RWByteAddressBuffer buffer)
{
    uint ret;
    buffer.GetDimensions(ret);
    return ret;
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID)
{
    uint v = (uint)0;

    uint uniform_index = uni.index;
    uint src = naga_mod(gid.x, 4u);
    uint dst_ = naga_mod(gid.x, 3u);
    uint in_len = ((NagaBufferLength(inputs[NonUniformResourceIndex(src)]) - 0) / 4);
    uint _e20 = asuint(inputs[NonUniformResourceIndex(src)].Load(naga_mod(gid.x, in_len)*4+0));
    v = _e20;
    uint _e22 = v;
    uint _e27 = asuint(inputs[uniform_index].Load(0+0));
    v = (_e22 + _e27);
    uint _e29 = v;
    uint _e34 = asuint(inputs[3].Load(4+0));
    v = (_e29 + _e34);
    Params p = params[NonUniformResourceIndex(src)];
    uint _e39 = v;
    v = ((_e39 * p.scale) + p.bias);
    uint _e44 = v;
    uint _e49 = params[uniform_index].offsets.y;
    v = (_e44 + _e49);
    uint _e51 = v;
    uint _e59 = params[0].offsets[naga_mod(gid.x, 4u)];
    v = (_e51 + _e59);
    uint out_len = ((NagaBufferLengthRW(outputs[NonUniformResourceIndex(dst_)]) - 8) / 4);
    uint _e71 = v;
    outputs[NonUniformResourceIndex(dst_)].Store(naga_mod(gid.x, out_len)*4+8, asuint(_e71));
    outputs[uniform_index].Store(naga_mod(gid.x, out_len)*4+8, asuint(in_len));
    uint _e82; outputs[NonUniformResourceIndex(dst_)].InterlockedAdd(0, 1u, _e82);
    { uint dummy = 0; outputs[2].InterlockedExchange(0, 7u, dummy); }
    uint _e91; outputs[NonUniformResourceIndex(dst_)].InterlockedExchange(0, 0u, _e91);
    _atomic_compare_exchange_result_Uint_4_ _e97; outputs[NonUniformResourceIndex(dst_)].InterlockedCompareExchange(0, _e91, (_e91 + 1u), _e97.old_value);
    _e97.exchanged = (_e97.old_value == _e91);
    uint _e101 = v;
    int _e103; outputs[NonUniformResourceIndex(dst_)].InterlockedMax(4, int(_e101), _e103);
    uint _e113; outputs[NonUniformResourceIndex(dst_)].InterlockedOr(0, 0, _e113);
    outputs[NonUniformResourceIndex(dst_)].Store(naga_mod(gid.x, out_len)*4+8, asuint(((_e113 + _e97.old_value) + uint(_e103))));
    return;
}
