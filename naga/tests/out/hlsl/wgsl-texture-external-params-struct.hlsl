struct NagaExternalTextureTransferFn {
    float a;
    float b;
    float g;
    float k;
};

struct NagaExternalTextureParams {
    row_major float4x4 yuv_conversion_matrix;
    row_major float3x3 gamut_conversion_matrix;
    int _pad2_0;
    NagaExternalTextureTransferFn src_tf;
    NagaExternalTextureTransferFn dst_tf;
    row_major float3x2 sample_transform;
    row_major float3x2 load_transform;
    uint2 size;
    uint num_planes;
    int _end_pad_0;
};

struct NagaExternalTextureParamsCbuffer {
    row_major float4x4 yuv_conversion_matrix;
    row_major float3x3 gamut_conversion_matrix;
    int _pad2_0;
    NagaExternalTextureTransferFn src_tf;
    NagaExternalTextureTransferFn dst_tf;
    float2 sample_transform_0; float2 sample_transform_1; float2 sample_transform_2;
    float2 load_transform_0; float2 load_transform_1; float2 load_transform_2;
    uint2 size;
    uint num_planes;
    int _end_pad_0;
};

struct NagaExternalTextureParams_std140_ {
    row_major float4x4 yuv_conversion_matrix;
    row_major float3x3 gamut_conversion_matrix;
    int _pad2_0;
    NagaExternalTextureTransferFn src_tf;
    NagaExternalTextureTransferFn dst_tf;
    float2 sample_transform_0_;
    float2 sample_transform_1_;
    float2 sample_transform_2_;
    float2 load_transform_0_;
    float2 load_transform_1_;
    float2 load_transform_2_;
    uint2 size;
    uint num_planes;
    int _end_pad_0;
};

Texture2D<float4> tex_plane0_: register(t0);
Texture2D<float4> tex_plane1_: register(t1);
Texture2D<float4> tex_plane2_: register(t2);
cbuffer tex_params: register(b3) { NagaExternalTextureParamsCbuffer tex_params; };
cbuffer u : register(b4) { NagaExternalTextureParams_std140_ u; }
RWByteAddressBuffer out_ : register(u5);
static NagaExternalTextureParams p = (NagaExternalTextureParams)0;

uint2 NagaExternalDimensions2D(Texture2D<float4> plane0, Texture2D<float4> plane1, Texture2D<float4> plane2, NagaExternalTextureParamsCbuffer params) {
    if (any(params.size)) {
        return params.size;
    } else {
        uint2 ret;
        plane0.GetDimensions(ret.x, ret.y);
        return ret;
    }
}

uint2 dimensions(Texture2D<float4> t_plane0_, Texture2D<float4> t_plane1_, Texture2D<float4> t_plane2_, NagaExternalTextureParamsCbuffer t_params)
{
    return NagaExternalDimensions2D(t_plane0_, t_plane1_, t_plane2_, t_params);
}

NagaExternalTextureParams ConstructNagaExternalTextureParams(float4x4 arg0, float3x3 arg1, NagaExternalTextureTransferFn arg2, NagaExternalTextureTransferFn arg3, float3x2 arg4, float3x2 arg5, uint2 arg6, uint arg7) {
    NagaExternalTextureParams ret = (NagaExternalTextureParams)0;
    ret.yuv_conversion_matrix = arg0;
    ret.gamut_conversion_matrix = arg1;
    ret.src_tf = arg2;
    ret.dst_tf = arg3;
    ret.sample_transform = arg4;
    ret.load_transform = arg5;
    ret.size = arg6;
    ret.num_planes = arg7;
    return ret;
}

NagaExternalTextureParams make_params()
{
    NagaExternalTextureParams ret = (NagaExternalTextureParams)0;

    NagaExternalTextureParams_std140_ _e1 = u;
    ret = ConstructNagaExternalTextureParams(_e1.yuv_conversion_matrix, _e1.gamut_conversion_matrix, _e1.src_tf, _e1.dst_tf, float3x2(_e1.sample_transform_0_, _e1.sample_transform_1_, _e1.sample_transform_2_), float3x2(_e1.load_transform_0_, _e1.load_transform_1_, _e1.load_transform_2_), _e1.size, _e1.num_planes);
    ret.sample_transform = float3x2(float2(1.0, 0.0), float2(0.0, 1.0), float2(0.0, 0.0));
    NagaExternalTextureParams _e29 = ret;
    const NagaExternalTextureParams nagaexternaltextureparams = _e29;
    return nagaexternaltextureparams;
}

[numthreads(1, 1, 1)]
void main()
{
    const NagaExternalTextureParams _e1 = make_params();
    p = _e1;
    float _e8 = p.sample_transform[1].y;
    out_.Store(0, asuint(_e8));
    float _e14 = u.load_transform_2_.x;
    out_.Store(4, asuint(_e14));
    const uint2 _e18 = dimensions(tex_plane0_, tex_plane1_, tex_plane2_, tex_params);
    out_.Store(8, asuint(float(_e18.x)));
    return;
}
