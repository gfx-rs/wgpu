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

struct StructWithMat
{
    f16mat4x2 m;
};

struct StructWithArrayOfStructOfMat
{
    StructWithMat a[4];
};

struct mat4x2f16_std140
{
    f16vec2 c_0;
    f16vec2 c_1;
    f16vec2 c_2;
    f16vec2 c_3;
};

struct StructWithMat_std140
{
    f16vec2 m_0;
    f16vec2 m_1;
    f16vec2 m_2;
    f16vec2 m_3;
};

struct StructWithArrayOfStructOfMat_std140
{
    StructWithMat_std140 a[4];
};

layout(set = 0, binding = 0, std430) buffer s_m
{
    f16mat4x2 _m0;
} s_m_1;

layout(set = 0, binding = 1, std140) uniform u_m
{
    mat4x2f16_std140 _m0;
} u_m_1;

layout(set = 1, binding = 0, std430) buffer s_sm
{
    StructWithMat _m0;
} s_sm_1;

layout(set = 1, binding = 1, std140) uniform u_sm
{
    StructWithMat_std140 _m0;
} u_sm_1;

layout(set = 2, binding = 0, std430) buffer s_am
{
    f16mat4x2 _m0[4];
} s_am_1;

layout(set = 2, binding = 1, std140) uniform u_am
{
    mat4x2f16_std140 _m0[4];
} u_am_1;

layout(set = 3, binding = 0, std430) buffer s_sasm
{
    StructWithArrayOfStructOfMat _m0;
} s_sasm_1;

layout(set = 3, binding = 1, std140) uniform u_sasm
{
    StructWithArrayOfStructOfMat_std140 _m0;
} u_sasm_1;

void main()
{
    StructWithMat _87[4] = StructWithMat[](StructWithMat(f16mat4x2(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)))), StructWithMat(f16mat4x2(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)))), StructWithMat(f16mat4x2(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)))), StructWithMat(f16mat4x2(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)))));
    StructWithMat_std140 v[4] = StructWithMat_std140[](StructWithMat_std140(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))), StructWithMat_std140(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))), StructWithMat_std140(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))), StructWithMat_std140(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))));
    int idx = 0;
    int idx_1 = 0;
    StructWithMat _82[4] = StructWithMat[](StructWithMat(f16mat4x2(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)))), StructWithMat(f16mat4x2(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)))), StructWithMat(f16mat4x2(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)))), StructWithMat(f16mat4x2(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)))));
    mat4x2f16_std140 v_1[4] = mat4x2f16_std140[](mat4x2f16_std140(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))), mat4x2f16_std140(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))), mat4x2f16_std140(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))), mat4x2f16_std140(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))));
    int idx_2 = 0;
    StructWithMat_std140 v_2[4] = StructWithMat_std140[](StructWithMat_std140(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))), StructWithMat_std140(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))), StructWithMat_std140(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))), StructWithMat_std140(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))));
    f16mat4x2 _76[4] = f16mat4x2[](f16mat4x2(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))), f16mat4x2(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))), f16mat4x2(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))), f16mat4x2(f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0)), f16vec2(float16_t(0.0))));
    int idx_3 = 0;
    idx_1 = 1;
    idx_1--;
    f16mat4x2 _118 = f16mat4x2(u_m_1._m0.c_0, u_m_1._m0.c_1, u_m_1._m0.c_2, u_m_1._m0.c_3);
    f16mat4x2 _138 = f16mat4x2(u_m_1._m0.c_0, u_m_1._m0.c_1, u_m_1._m0.c_2, u_m_1._m0.c_3);
    f16mat4x2 _153 = f16mat4x2(u_m_1._m0.c_0, u_m_1._m0.c_1, u_m_1._m0.c_2, u_m_1._m0.c_3);
    s_m_1._m0 = f16mat4x2(u_m_1._m0.c_0, u_m_1._m0.c_1, u_m_1._m0.c_2, u_m_1._m0.c_3);
    s_m_1._m0[0u] = u_m_1._m0.c_0;
    s_m_1._m0[idx_1] = _118[idx_1];
    s_m_1._m0[0u].x = u_m_1._m0.c_0.x;
    s_m_1._m0[0u][idx_1] = u_m_1._m0.c_0[idx_1];
    s_m_1._m0[idx_1].x = _138[idx_1].x;
    s_m_1._m0[idx_1][idx_1] = _153[idx_1][idx_1];
    idx_2 = 1;
    idx_2--;
    f16mat4x2 _199 = f16mat4x2(u_sm_1._m0.m_0, u_sm_1._m0.m_1, u_sm_1._m0.m_2, u_sm_1._m0.m_3);
    f16mat4x2 _217 = f16mat4x2(u_sm_1._m0.m_0, u_sm_1._m0.m_1, u_sm_1._m0.m_2, u_sm_1._m0.m_3);
    f16mat4x2 _231 = f16mat4x2(u_sm_1._m0.m_0, u_sm_1._m0.m_1, u_sm_1._m0.m_2, u_sm_1._m0.m_3);
    s_sm_1._m0 = StructWithMat(f16mat4x2(u_sm_1._m0.m_0, u_sm_1._m0.m_1, u_sm_1._m0.m_2, u_sm_1._m0.m_3));
    s_sm_1._m0.m = f16mat4x2(u_sm_1._m0.m_0, u_sm_1._m0.m_1, u_sm_1._m0.m_2, u_sm_1._m0.m_3);
    s_sm_1._m0.m[0u] = u_sm_1._m0.m_0;
    s_sm_1._m0.m[idx_2] = _199[idx_2];
    s_sm_1._m0.m[0u].x = u_sm_1._m0.m_0.x;
    s_sm_1._m0.m[0u][idx_2] = u_sm_1._m0.m_0[idx_2];
    s_sm_1._m0.m[idx_2].x = _217[idx_2].x;
    s_sm_1._m0.m[idx_2][idx_2] = _231[idx_2][idx_2];
    idx_3 = 1;
    idx_3--;
    v_1 = u_am_1._m0;
    _76 = f16mat4x2[](f16mat4x2(v_1[0].c_0, v_1[0].c_1, v_1[0].c_2, v_1[0].c_3), f16mat4x2(v_1[1].c_0, v_1[1].c_1, v_1[1].c_2, v_1[1].c_3), f16mat4x2(v_1[2].c_0, v_1[2].c_1, v_1[2].c_2, v_1[2].c_3), f16mat4x2(v_1[3].c_0, v_1[3].c_1, v_1[3].c_2, v_1[3].c_3));
    f16mat4x2 _307 = f16mat4x2(u_am_1._m0[0u].c_0, u_am_1._m0[0u].c_1, u_am_1._m0[0u].c_2, u_am_1._m0[0u].c_3);
    f16mat4x2 _324 = f16mat4x2(u_am_1._m0[idx_3].c_0, u_am_1._m0[idx_3].c_1, u_am_1._m0[idx_3].c_2, u_am_1._m0[idx_3].c_3);
    f16mat4x2 _342 = f16mat4x2(u_am_1._m0[0u].c_0, u_am_1._m0[0u].c_1, u_am_1._m0[0u].c_2, u_am_1._m0[0u].c_3);
    f16mat4x2 _356 = f16mat4x2(u_am_1._m0[0u].c_0, u_am_1._m0[0u].c_1, u_am_1._m0[0u].c_2, u_am_1._m0[0u].c_3);
    f16mat4x2 _377 = f16mat4x2(u_am_1._m0[idx_3].c_0, u_am_1._m0[idx_3].c_1, u_am_1._m0[idx_3].c_2, u_am_1._m0[idx_3].c_3);
    f16mat4x2 _392 = f16mat4x2(u_am_1._m0[idx_3].c_0, u_am_1._m0[idx_3].c_1, u_am_1._m0[idx_3].c_2, u_am_1._m0[idx_3].c_3);
    s_am_1._m0 = _76;
    s_am_1._m0[0u] = f16mat4x2(u_am_1._m0[0u].c_0, u_am_1._m0[0u].c_1, u_am_1._m0[0u].c_2, u_am_1._m0[0u].c_3);
    s_am_1._m0[idx_3] = f16mat4x2(u_am_1._m0[idx_3].c_0, u_am_1._m0[idx_3].c_1, u_am_1._m0[idx_3].c_2, u_am_1._m0[idx_3].c_3);
    s_am_1._m0[0u][0u] = u_am_1._m0[0u].c_0;
    s_am_1._m0[0u][idx_3] = _307[idx_3];
    s_am_1._m0[idx_3][0u] = u_am_1._m0[idx_3].c_0;
    s_am_1._m0[idx_3][idx_3] = _324[idx_3];
    s_am_1._m0[0u][0u].x = u_am_1._m0[0u].c_0.x;
    s_am_1._m0[0u][0u][idx_3] = u_am_1._m0[0u].c_0[idx_3];
    s_am_1._m0[0u][idx_3].x = _342[idx_3].x;
    s_am_1._m0[0u][idx_3][idx_3] = _356[idx_3][idx_3];
    s_am_1._m0[idx_3][0u].x = u_am_1._m0[idx_3].c_0.x;
    s_am_1._m0[idx_3][0u][idx_3] = u_am_1._m0[idx_3].c_0[idx_3];
    s_am_1._m0[idx_3][idx_3].x = _377[idx_3].x;
    s_am_1._m0[idx_3][idx_3][idx_3] = _392[idx_3][idx_3];
    idx = 1;
    idx--;
    v = u_sasm_1._m0.a;
    _82 = StructWithMat[](StructWithMat(f16mat4x2(v[0].m_0, v[0].m_1, v[0].m_2, v[0].m_3)), StructWithMat(f16mat4x2(v[1].m_0, v[1].m_1, v[1].m_2, v[1].m_3)), StructWithMat(f16mat4x2(v[2].m_0, v[2].m_1, v[2].m_2, v[2].m_3)), StructWithMat(f16mat4x2(v[3].m_0, v[3].m_1, v[3].m_2, v[3].m_3)));
    v_2 = u_sasm_1._m0.a;
    _87 = StructWithMat[](StructWithMat(f16mat4x2(v_2[0].m_0, v_2[0].m_1, v_2[0].m_2, v_2[0].m_3)), StructWithMat(f16mat4x2(v_2[1].m_0, v_2[1].m_1, v_2[1].m_2, v_2[1].m_3)), StructWithMat(f16mat4x2(v_2[2].m_0, v_2[2].m_1, v_2[2].m_2, v_2[2].m_3)), StructWithMat(f16mat4x2(v_2[3].m_0, v_2[3].m_1, v_2[3].m_2, v_2[3].m_3)));
    f16mat4x2 _527 = f16mat4x2(u_sasm_1._m0.a[0u].m_0, u_sasm_1._m0.a[0u].m_1, u_sasm_1._m0.a[0u].m_2, u_sasm_1._m0.a[0u].m_3);
    f16mat4x2 _544 = f16mat4x2(u_sasm_1._m0.a[idx].m_0, u_sasm_1._m0.a[idx].m_1, u_sasm_1._m0.a[idx].m_2, u_sasm_1._m0.a[idx].m_3);
    f16mat4x2 _562 = f16mat4x2(u_sasm_1._m0.a[0u].m_0, u_sasm_1._m0.a[0u].m_1, u_sasm_1._m0.a[0u].m_2, u_sasm_1._m0.a[0u].m_3);
    f16mat4x2 _576 = f16mat4x2(u_sasm_1._m0.a[0u].m_0, u_sasm_1._m0.a[0u].m_1, u_sasm_1._m0.a[0u].m_2, u_sasm_1._m0.a[0u].m_3);
    f16mat4x2 _597 = f16mat4x2(u_sasm_1._m0.a[idx].m_0, u_sasm_1._m0.a[idx].m_1, u_sasm_1._m0.a[idx].m_2, u_sasm_1._m0.a[idx].m_3);
    f16mat4x2 _612 = f16mat4x2(u_sasm_1._m0.a[idx].m_0, u_sasm_1._m0.a[idx].m_1, u_sasm_1._m0.a[idx].m_2, u_sasm_1._m0.a[idx].m_3);
    s_sasm_1._m0 = StructWithArrayOfStructOfMat(_82);
    s_sasm_1._m0.a = _87;
    s_sasm_1._m0.a[0u].m = f16mat4x2(u_sasm_1._m0.a[0u].m_0, u_sasm_1._m0.a[0u].m_1, u_sasm_1._m0.a[0u].m_2, u_sasm_1._m0.a[0u].m_3);
    s_sasm_1._m0.a[idx].m = f16mat4x2(u_sasm_1._m0.a[idx].m_0, u_sasm_1._m0.a[idx].m_1, u_sasm_1._m0.a[idx].m_2, u_sasm_1._m0.a[idx].m_3);
    s_sasm_1._m0.a[0u].m[0u] = u_sasm_1._m0.a[0u].m_0;
    s_sasm_1._m0.a[0u].m[idx] = _527[idx];
    s_sasm_1._m0.a[idx].m[0u] = u_sasm_1._m0.a[idx].m_0;
    s_sasm_1._m0.a[idx].m[idx] = _544[idx];
    s_sasm_1._m0.a[0u].m[0u].x = u_sasm_1._m0.a[0u].m_0.x;
    s_sasm_1._m0.a[0u].m[0u][idx] = u_sasm_1._m0.a[0u].m_0[idx];
    s_sasm_1._m0.a[0u].m[idx].x = _562[idx].x;
    s_sasm_1._m0.a[0u].m[idx][idx] = _576[idx][idx];
    s_sasm_1._m0.a[idx].m[0u].x = u_sasm_1._m0.a[idx].m_0.x;
    s_sasm_1._m0.a[idx].m[0u][idx] = u_sasm_1._m0.a[idx].m_0[idx];
    s_sasm_1._m0.a[idx].m[idx].x = _597[idx].x;
    s_sasm_1._m0.a[idx].m[idx][idx] = _612[idx][idx];
}

