#version 460
#if defined(GL_AMD_gpu_shader_half_float)
#extension GL_AMD_gpu_shader_half_float : require
#elif defined(GL_EXT_shader_explicit_arithmetic_types_float16)
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#else
#error No extension available for FP16.
#endif
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct _19
{
    uint _m0;
    int _m1;
    float _m2;
    float16_t _m3;
    f16vec2 _m4;
    f16vec3 _m5;
    f16vec4 _m6;
    float16_t _m7;
    f16mat2 _m8;
    f16mat2x3 _m9;
    f16mat2x4 _m10;
    f16mat3x2 _m11;
    f16mat3 _m12;
    f16mat3x4 _m13;
    f16mat4x2 _m14;
    f16mat4x3 _m15;
    f16mat4 _m16;
};

struct _22
{
    float16_t _m0[2];
};

struct _23
{
    float16_t _m0;
    float16_t _m1;
    f16vec3 _m2;
    float16_t _m3;
    float16_t _m4;
    uint _m5;
};

struct _24
{
    uint _m0;
    int _m1;
    float _m2;
    float16_t _m3;
    f16vec2 _m4;
    f16vec3 _m5;
    f16vec4 _m6;
    float16_t _m7;
    f16vec2 _m8;
    f16vec2 _m9;
    f16vec3 _m10;
    f16vec3 _m11;
    f16vec4 _m12;
    f16vec4 _m13;
    f16vec2 _m14;
    f16vec2 _m15;
    f16vec2 _m16;
    f16vec3 _m17;
    f16vec3 _m18;
    f16vec3 _m19;
    f16vec4 _m20;
    f16vec4 _m21;
    f16vec4 _m22;
    f16vec2 _m23;
    f16vec2 _m24;
    f16vec2 _m25;
    f16vec2 _m26;
    f16vec3 _m27;
    f16vec3 _m28;
    f16vec3 _m29;
    f16vec3 _m30;
    f16vec4 _m31;
    f16vec4 _m32;
    f16vec4 _m33;
    f16vec4 _m34;
};

layout(set = 0, binding = 0, std140) uniform _30_29
{
    _24 _m0;
} _29;

layout(set = 0, binding = 1, std430) readonly buffer _33_32
{
    _19 _m0;
} _32;

layout(set = 0, binding = 2, std430) readonly buffer _36_35
{
    _22 _m0;
} _35;

layout(set = 0, binding = 3, std430) buffer _39_38
{
    _19 _m0;
} _38;

layout(set = 0, binding = 4, std430) buffer _42_41
{
    _22 _m0;
} _41;

float16_t _27 = float16_t(1.0);

void main()
{
    _23 _68 = _23(float16_t(0.0), float16_t(0.0), f16vec3(float16_t(0.0)), float16_t(0.0), float16_t(0.0), 0u);
    float16_t _73 = float16_t(0.0);
    float16_t _65 = float16_t(0.0);
    float16_t _71 = float16_t(0.0);
    _65 = float16_t(2.0);
    _68 = _23(float16_t(0.0), float16_t(0.0), f16vec3(float16_t(0.0)), float16_t(0.0), float16_t(0.0), 0u);
    _71 = float16_t(15.203125);
    _71 += float16_t(-33344.0);
    _71 += (_71 + float16_t(5.0));
    _71 += float16_t(_29._m0._m2 + float(_71));
    _71 += f16vec3(_29._m0._m3).z;
    _38._m0._m1 = 65504;
    _38._m0._m1 = -65504;
    _38._m0._m0 = 65504u;
    _38._m0._m0 = 0u;
    _38._m0._m2 = 65504.0;
    _38._m0._m2 = -65504.0;
    _38._m0._m3 = _29._m0._m3 + _32._m0._m3;
    _38._m0._m4 = _29._m0._m4 + _32._m0._m4;
    _38._m0._m5 = _29._m0._m5 + _32._m0._m5;
    _38._m0._m6 = _29._m0._m6 + _32._m0._m6;
    f16mat2 _150 = f16mat2(_29._m0._m8, _29._m0._m9);
    _38._m0._m8 = f16mat2(_150[0] + _32._m0._m8[0], _150[1] + _32._m0._m8[1]);
    f16mat2x3 _168 = f16mat2x3(_29._m0._m10, _29._m0._m11);
    _38._m0._m9 = f16mat2x3(_168[0] + _32._m0._m9[0], _168[1] + _32._m0._m9[1]);
    f16mat2x4 _186 = f16mat2x4(_29._m0._m12, _29._m0._m13);
    _38._m0._m10 = f16mat2x4(_186[0] + _32._m0._m10[0], _186[1] + _32._m0._m10[1]);
    f16mat3x2 _207 = f16mat3x2(_29._m0._m14, _29._m0._m15, _29._m0._m16);
    _38._m0._m11 = f16mat3x2(_207[0] + _32._m0._m11[0], _207[1] + _32._m0._m11[1], _207[2] + _32._m0._m11[2]);
    f16mat3 _231 = f16mat3(_29._m0._m17, _29._m0._m18, _29._m0._m19);
    _38._m0._m12 = f16mat3(_231[0] + _32._m0._m12[0], _231[1] + _32._m0._m12[1], _231[2] + _32._m0._m12[2]);
    f16mat3x4 _255 = f16mat3x4(_29._m0._m20, _29._m0._m21, _29._m0._m22);
    _38._m0._m13 = f16mat3x4(_255[0] + _32._m0._m13[0], _255[1] + _32._m0._m13[1], _255[2] + _32._m0._m13[2]);
    f16mat4x2 _282 = f16mat4x2(_29._m0._m23, _29._m0._m24, _29._m0._m25, _29._m0._m26);
    _38._m0._m14 = f16mat4x2(_282[0] + _32._m0._m14[0], _282[1] + _32._m0._m14[1], _282[2] + _32._m0._m14[2], _282[3] + _32._m0._m14[3]);
    f16mat4x3 _312 = f16mat4x3(_29._m0._m27, _29._m0._m28, _29._m0._m29, _29._m0._m30);
    _38._m0._m15 = f16mat4x3(_312[0] + _32._m0._m15[0], _312[1] + _32._m0._m15[1], _312[2] + _32._m0._m15[2], _312[3] + _32._m0._m15[3]);
    f16mat4 _342 = f16mat4(_29._m0._m31, _29._m0._m32, _29._m0._m33, _29._m0._m34);
    _38._m0._m16 = f16mat4(_342[0] + _32._m0._m16[0], _342[1] + _32._m0._m16[1], _342[2] + _32._m0._m16[2], _342[3] + _32._m0._m16[3]);
    _41._m0._m0 = _35._m0._m0;
    _71 += abs(_71);
    _71 += clamp(_71, _71, _71);
    _71 += dot(f16vec2(_71), f16vec2(_71));
    _71 += max(_71, _71);
    _71 += min(_71, _71);
    _71 += sign(_71);
    _71 += float16_t(1.0);
    _38._m0._m4 = f16vec2(vec2(_29._m0._m4));
    _38._m0._m5 = f16vec3(vec3(_29._m0._m5));
    _38._m0._m6 = f16vec4(vec4(_29._m0._m6));
    f16mat2 _418 = f16mat2(_29._m0._m8, _29._m0._m9);
    mat2 _424 = mat2(vec2(_418[0]), vec2(_418[1]));
    _38._m0._m8 = f16mat2(f16vec2(_424[0]), f16vec2(_424[1]));
    f16mat2x3 _435 = f16mat2x3(_29._m0._m10, _29._m0._m11);
    mat2x3 _441 = mat2x3(vec3(_435[0]), vec3(_435[1]));
    _38._m0._m9 = f16mat2x3(f16vec3(_441[0]), f16vec3(_441[1]));
    f16mat2x4 _452 = f16mat2x4(_29._m0._m12, _29._m0._m13);
    mat2x4 _458 = mat2x4(vec4(_452[0]), vec4(_452[1]));
    _38._m0._m10 = f16mat2x4(f16vec4(_458[0]), f16vec4(_458[1]));
    f16mat3x2 _471 = f16mat3x2(_29._m0._m14, _29._m0._m15, _29._m0._m16);
    mat3x2 _479 = mat3x2(vec2(_471[0]), vec2(_471[1]), vec2(_471[2]));
    _38._m0._m11 = f16mat3x2(f16vec2(_479[0]), f16vec2(_479[1]), f16vec2(_479[2]));
    f16mat3 _494 = f16mat3(_29._m0._m17, _29._m0._m18, _29._m0._m19);
    mat3 _502 = mat3(vec3(_494[0]), vec3(_494[1]), vec3(_494[2]));
    _38._m0._m12 = f16mat3(f16vec3(_502[0]), f16vec3(_502[1]), f16vec3(_502[2]));
    f16mat3x4 _517 = f16mat3x4(_29._m0._m20, _29._m0._m21, _29._m0._m22);
    mat3x4 _525 = mat3x4(vec4(_517[0]), vec4(_517[1]), vec4(_517[2]));
    _38._m0._m13 = f16mat3x4(f16vec4(_525[0]), f16vec4(_525[1]), f16vec4(_525[2]));
    f16mat4x2 _542 = f16mat4x2(_29._m0._m23, _29._m0._m24, _29._m0._m25, _29._m0._m26);
    mat4x2 _552 = mat4x2(vec2(_542[0]), vec2(_542[1]), vec2(_542[2]), vec2(_542[3]));
    _38._m0._m14 = f16mat4x2(f16vec2(_552[0]), f16vec2(_552[1]), f16vec2(_552[2]), f16vec2(_552[3]));
    f16mat4x3 _571 = f16mat4x3(_29._m0._m27, _29._m0._m28, _29._m0._m29, _29._m0._m30);
    mat4x3 _581 = mat4x3(vec3(_571[0]), vec3(_571[1]), vec3(_571[2]), vec3(_571[3]));
    _38._m0._m15 = f16mat4x3(f16vec3(_581[0]), f16vec3(_581[1]), f16vec3(_581[2]), f16vec3(_581[3]));
    f16mat4 _600 = f16mat4(_29._m0._m31, _29._m0._m32, _29._m0._m33, _29._m0._m34);
    mat4 _610 = mat4(vec4(_600[0]), vec4(_600[1]), vec4(_600[2]), vec4(_600[3]));
    _38._m0._m16 = f16mat4(f16vec4(_610[0]), f16vec4(_610[1]), f16vec4(_610[2]), f16vec4(_610[3]));
    _73 = _71;
    _38._m0._m7 = _73;
}

