struct UniformIndex {
    uint index;
};

struct Inner {
    uint y;
};

struct FragmentIn {
    nointerpolation uint index : LOC0;
};

ByteAddressBuffer storage_array[10] : register(t0);
ByteAddressBuffer plain_storage : register(t10);
cbuffer uni : register(b0, space1) { UniformIndex uni; }

struct FragmentInput_main {
    nointerpolation uint index : LOC0;
};

uint NagaBufferLength(ByteAddressBuffer buffer)
{
    uint ret;
    buffer.GetDimensions(ret);
    return ret;
}

uint main(FragmentInput_main fragmentinput_main) : SV_Target0
{
    FragmentIn fragment_in = { fragmentinput_main.index };
    uint u1_ = 0u;

    uint uniform_index = uni.index;
    uint non_uniform_index = fragment_in.index;
    uint _e7 = u1_;
    uint _e11 = asuint(storage_array[0].Load(0));
    u1_ = (_e7 + _e11);
    uint _e13 = u1_;
    uint _e17 = asuint(storage_array[uniform_index].Load(0));
    u1_ = (_e13 + _e17);
    uint _e19 = u1_;
    uint _e23 = asuint(storage_array[NonUniformResourceIndex(non_uniform_index)].Load(0));
    u1_ = (_e19 + _e23);
    uint _e25 = u1_;
    uint _e29 = asuint(storage_array[7].Load(0));
    u1_ = (_e25 + _e29);
    uint _e31 = u1_;
    uint _e36 = asuint(storage_array[0].Load(0+4));
    u1_ = (_e31 + _e36);
    uint _e38 = u1_;
    uint _e43 = asuint(storage_array[uniform_index].Load(0+4));
    u1_ = (_e38 + _e43);
    uint _e45 = u1_;
    uint _e50 = asuint(storage_array[NonUniformResourceIndex(non_uniform_index)].Load(0+4));
    u1_ = (_e45 + _e50);
    uint _e52 = u1_;
    uint _e57 = asuint(storage_array[7].Load(0+4));
    u1_ = (_e52 + _e57);
    uint _e59 = u1_;
    u1_ = (_e59 + ((NagaBufferLength(storage_array[0]) - 8) / 4));
    uint _e65 = u1_;
    u1_ = (_e65 + ((NagaBufferLength(storage_array[uniform_index]) - 8) / 4));
    uint _e71 = u1_;
    u1_ = (_e71 + ((NagaBufferLength(storage_array[NonUniformResourceIndex(non_uniform_index)]) - 8) / 4));
    uint _e77 = u1_;
    u1_ = (_e77 + ((NagaBufferLength(storage_array[7]) - 8) / 4));
    uint _e83 = u1_;
    int _e88 = asint(storage_array[0].Load(0+8));
    u1_ = (_e83 + asuint(_e88));
    uint _e91 = u1_;
    int _e96 = asint(storage_array[uniform_index].Load(0+8));
    u1_ = (_e91 + asuint(_e96));
    uint _e99 = u1_;
    int _e104 = asint(storage_array[NonUniformResourceIndex(non_uniform_index)].Load(0+8));
    u1_ = (_e99 + asuint(_e104));
    uint _e107 = u1_;
    int _e112 = asint(storage_array[7].Load(0+8));
    u1_ = (_e107 + asuint(_e112));
    uint _e115 = u1_;
    uint _e119 = asuint(plain_storage.Load(0+0));
    u1_ = (_e115 + _e119);
    uint _e121 = u1_;
    u1_ = (_e121 + ((NagaBufferLength(plain_storage) - 0) / 4));
    uint _e126 = u1_;
    return _e126;
}
