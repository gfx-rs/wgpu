#version 310 es
#extension GL_OES_EGL_image_external_essl3 : require

precision highp float;
precision highp int;

struct NagaExternalTextureTransferFn {
    float a;
    float b;
    float g;
    float k;
};
struct NagaExternalTextureParams {
    mat4x4 yuv_conversion_matrix;
    mat3x3 gamut_conversion_matrix;
    NagaExternalTextureTransferFn src_tf;
    NagaExternalTextureTransferFn dst_tf;
    vec2 sample_transform_0;
    vec2 sample_transform_1;
    vec2 sample_transform_2;
    vec2 load_transform_0;
    vec2 load_transform_1;
    vec2 load_transform_2;
    uvec2 size;
    uint num_planes;
};
layout(binding = 0) uniform highp samplerExternalOES _group_0_binding_0_fs;

layout(std140, binding = 0) uniform NagaExternalTextureParams_block_0Fragment { NagaExternalTextureParams _member; } _group_0_binding_0_fs_params;

layout(location = 0) out vec4 _fs2p_location0;

vec4 nagaSampleExternalTexture(highp samplerExternalOES tex, NagaExternalTextureParams params, vec2 coords) {
    mat3x2 sample_transform = mat3x2(params.sample_transform_0, params.sample_transform_1, params.sample_transform_2);
    coords = sample_transform * vec3(coords, 1.0);
    vec2 bounds_min = sample_transform * vec3(0.0, 0.0, 1.0);
    vec2 bounds_max = sample_transform * vec3(1.0, 1.0, 1.0);
    vec4 bounds = vec4(min(bounds_min, bounds_max), max(bounds_min, bounds_max));
    vec2 size = vec2(textureSize(tex, 0));
    vec2 half_texel = vec2(0.5) / size;
    vec2 clamped = clamp(coords, bounds.xy + half_texel, bounds.zw - half_texel);
    vec4 srcColor = texture(tex, clamped);
    vec3 srcGammaRgb = srcColor.rgb;
    vec3 srcLinearRgb = mix(
        pow(max((srcGammaRgb + params.src_tf.a - 1.0) / params.src_tf.a, vec3(0.0)), vec3(params.src_tf.g)),
        srcGammaRgb / params.src_tf.k,
        lessThan(srcGammaRgb, vec3(params.src_tf.k * params.src_tf.b)));
    vec3 dstLinearRgb = params.gamut_conversion_matrix * srcLinearRgb;
    vec3 dstGammaRgb = mix(
        params.dst_tf.a * pow(max(dstLinearRgb, vec3(0.0)), vec3(1.0 / params.dst_tf.g)) - (params.dst_tf.a - 1.0),
        params.dst_tf.k * dstLinearRgb,
        lessThan(dstLinearRgb, vec3(params.dst_tf.b)));
    return vec4(dstGammaRgb, srcColor.a);
}

vec4 nagaTextureLoadExternal(highp samplerExternalOES tex, NagaExternalTextureParams params, uvec2 coords) {
    uvec2 tex_size = uvec2(textureSize(tex, 0));
    uvec2 cropped_size = any(notEqual(params.size, uvec2(0u))) ? params.size : tex_size;
    coords = min(coords, cropped_size - uvec2(1u));
    mat3x2 load_transform = mat3x2(params.load_transform_0, params.load_transform_1, params.load_transform_2);
    ivec2 transformed = ivec2(round(load_transform * vec3(vec2(coords), 1.0)));
    vec4 srcColor = texelFetch(tex, transformed, 0);
    vec3 srcGammaRgb = srcColor.rgb;
    vec3 srcLinearRgb = mix(
        pow(max((srcGammaRgb + params.src_tf.a - 1.0) / params.src_tf.a, vec3(0.0)), vec3(params.src_tf.g)),
        srcGammaRgb / params.src_tf.k,
        lessThan(srcGammaRgb, vec3(params.src_tf.k * params.src_tf.b)));
    vec3 dstLinearRgb = params.gamut_conversion_matrix * srcLinearRgb;
    vec3 dstGammaRgb = mix(
        params.dst_tf.a * pow(max(dstLinearRgb, vec3(0.0)), vec3(1.0 / params.dst_tf.g)) - (params.dst_tf.a - 1.0),
        params.dst_tf.k * dstLinearRgb,
        lessThan(dstLinearRgb, vec3(params.dst_tf.b)));
    return vec4(dstGammaRgb, srcColor.a);
}

uvec2 nagaTextureDimensionsExternal(highp samplerExternalOES tex, NagaExternalTextureParams params) {
    return any(notEqual(params.size, uvec2(0u))) ? params.size : uvec2(textureSize(tex, 0));
}

vec4 test(highp samplerExternalOES t, NagaExternalTextureParams t_params) {
    vec4 a = vec4(0.0);
    vec4 b = vec4(0.0);
    vec4 c = vec4(0.0);
    uvec2 d = uvec2(0u);
    vec4 _e4 = nagaSampleExternalTexture(t, t_params, vec2(0.0));
    a = _e4;
    vec4 _e8 = nagaTextureLoadExternal(t, t_params, uvec2(ivec2(0)));
    b = _e8;
    vec4 _e12 = nagaTextureLoadExternal(t, t_params, uvec2(uvec2(0u)));
    c = _e12;
    d = uvec2(nagaTextureDimensionsExternal(t, t_params).xy);
    vec4 _e16 = a;
    vec4 _e17 = b;
    vec4 _e19 = c;
    uvec2 _e21 = d;
    return (((_e16 + _e17) + _e19) + vec2(_e21).xyxy);
}

void main() {
    vec4 _e1 = test(_group_0_binding_0_fs, _group_0_binding_0_fs_params._member);
    _fs2p_location0 = _e1;
    return;
}

