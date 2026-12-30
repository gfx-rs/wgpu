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

struct mat3x2f32_std140_ {
    float2 c_0_;
    float2 c_1_;
    float2 c_2_;
};

Texture2D<float4> tex_plane0_: register(t0);
Texture2D<float4> tex_plane1_: register(t1);
Texture2D<float4> tex_plane2_: register(t2);
cbuffer tex_params: register(b3) { NagaExternalTextureParamsCbuffer tex_params; };
cbuffer m : register(b4) { mat3x2f32_std140_ m; }
RWByteAddressBuffer out_ : register(u5);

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

[numthreads(1, 1, 1)]
void main()
{
    float _e5 = m.c_1_.y;
    out_.Store(0, asuint(_e5));
    const uint2 _e9 = dimensions(tex_plane0_, tex_plane1_, tex_plane2_, tex_params);
    out_.Store(4, asuint(float(_e9.x)));
    return;
}
