#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

struct StructWithMat
{
    mat2 m;
};

struct StructWithArrayOfStructOfMat
{
    StructWithMat a[4];
};

struct mat2x2f32_std140
{
    vec2 c_0;
    vec2 c_1;
};

struct StructWithMat_std140
{
    vec2 m_0;
    vec2 m_1;
};

struct StructWithArrayOfStructOfMat_std140
{
    StructWithMat_std140 a[4];
};

layout(set = 0, binding = 0, std430) buffer s_m
{
    mat2 _m0;
} s_m_1;

layout(set = 0, binding = 1, std140) uniform u_m
{
    mat2x2f32_std140 _m0;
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
    mat2 _m0[4];
} s_am_1;

layout(set = 2, binding = 1, std140) uniform u_am
{
    mat2x2f32_std140 _m0[4];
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
    StructWithMat _87[4] = StructWithMat[](StructWithMat(mat2(vec2(0.0), vec2(0.0))), StructWithMat(mat2(vec2(0.0), vec2(0.0))), StructWithMat(mat2(vec2(0.0), vec2(0.0))), StructWithMat(mat2(vec2(0.0), vec2(0.0))));
    StructWithMat_std140 v[4] = StructWithMat_std140[](StructWithMat_std140(vec2(0.0), vec2(0.0)), StructWithMat_std140(vec2(0.0), vec2(0.0)), StructWithMat_std140(vec2(0.0), vec2(0.0)), StructWithMat_std140(vec2(0.0), vec2(0.0)));
    int idx = 0;
    int idx_1 = 0;
    StructWithMat _82[4] = StructWithMat[](StructWithMat(mat2(vec2(0.0), vec2(0.0))), StructWithMat(mat2(vec2(0.0), vec2(0.0))), StructWithMat(mat2(vec2(0.0), vec2(0.0))), StructWithMat(mat2(vec2(0.0), vec2(0.0))));
    mat2x2f32_std140 v_1[4] = mat2x2f32_std140[](mat2x2f32_std140(vec2(0.0), vec2(0.0)), mat2x2f32_std140(vec2(0.0), vec2(0.0)), mat2x2f32_std140(vec2(0.0), vec2(0.0)), mat2x2f32_std140(vec2(0.0), vec2(0.0)));
    int idx_2 = 0;
    StructWithMat_std140 v_2[4] = StructWithMat_std140[](StructWithMat_std140(vec2(0.0), vec2(0.0)), StructWithMat_std140(vec2(0.0), vec2(0.0)), StructWithMat_std140(vec2(0.0), vec2(0.0)), StructWithMat_std140(vec2(0.0), vec2(0.0)));
    mat2 _76[4] = mat2[](mat2(vec2(0.0), vec2(0.0)), mat2(vec2(0.0), vec2(0.0)), mat2(vec2(0.0), vec2(0.0)), mat2(vec2(0.0), vec2(0.0)));
    int idx_3 = 0;
    idx_1 = 1;
    idx_1--;
    mat2 _108 = mat2(u_m_1._m0.c_0, u_m_1._m0.c_1);
    mat2 _124 = mat2(u_m_1._m0.c_0, u_m_1._m0.c_1);
    mat2 _135 = mat2(u_m_1._m0.c_0, u_m_1._m0.c_1);
    s_m_1._m0 = mat2(u_m_1._m0.c_0, u_m_1._m0.c_1);
    s_m_1._m0[0u] = u_m_1._m0.c_0;
    s_m_1._m0[idx_1] = _108[idx_1];
    s_m_1._m0[0u].x = u_m_1._m0.c_0.x;
    s_m_1._m0[0u][idx_1] = u_m_1._m0.c_0[idx_1];
    s_m_1._m0[idx_1].x = _124[idx_1].x;
    s_m_1._m0[idx_1][idx_1] = _135[idx_1][idx_1];
    idx_2 = 1;
    idx_2--;
    mat2 _171 = mat2(u_sm_1._m0.m_0, u_sm_1._m0.m_1);
    mat2 _185 = mat2(u_sm_1._m0.m_0, u_sm_1._m0.m_1);
    mat2 _195 = mat2(u_sm_1._m0.m_0, u_sm_1._m0.m_1);
    s_sm_1._m0 = StructWithMat(mat2(u_sm_1._m0.m_0, u_sm_1._m0.m_1));
    s_sm_1._m0.m = mat2(u_sm_1._m0.m_0, u_sm_1._m0.m_1);
    s_sm_1._m0.m[0u] = u_sm_1._m0.m_0;
    s_sm_1._m0.m[idx_2] = _171[idx_2];
    s_sm_1._m0.m[0u].x = u_sm_1._m0.m_0.x;
    s_sm_1._m0.m[0u][idx_2] = u_sm_1._m0.m_0[idx_2];
    s_sm_1._m0.m[idx_2].x = _185[idx_2].x;
    s_sm_1._m0.m[idx_2][idx_2] = _195[idx_2][idx_2];
    idx_3 = 1;
    idx_3--;
    v_1 = u_am_1._m0;
    _76 = mat2[](mat2(v_1[0].c_0, v_1[0].c_1), mat2(v_1[1].c_0, v_1[1].c_1), mat2(v_1[2].c_0, v_1[2].c_1), mat2(v_1[3].c_0, v_1[3].c_1));
    mat2 _251 = mat2(u_am_1._m0[0u].c_0, u_am_1._m0[0u].c_1);
    mat2 _264 = mat2(u_am_1._m0[idx_3].c_0, u_am_1._m0[idx_3].c_1);
    mat2 _278 = mat2(u_am_1._m0[0u].c_0, u_am_1._m0[0u].c_1);
    mat2 _288 = mat2(u_am_1._m0[0u].c_0, u_am_1._m0[0u].c_1);
    mat2 _305 = mat2(u_am_1._m0[idx_3].c_0, u_am_1._m0[idx_3].c_1);
    mat2 _316 = mat2(u_am_1._m0[idx_3].c_0, u_am_1._m0[idx_3].c_1);
    s_am_1._m0 = _76;
    s_am_1._m0[0u] = mat2(u_am_1._m0[0u].c_0, u_am_1._m0[0u].c_1);
    s_am_1._m0[idx_3] = mat2(u_am_1._m0[idx_3].c_0, u_am_1._m0[idx_3].c_1);
    s_am_1._m0[0u][0u] = u_am_1._m0[0u].c_0;
    s_am_1._m0[0u][idx_3] = _251[idx_3];
    s_am_1._m0[idx_3][0u] = u_am_1._m0[idx_3].c_0;
    s_am_1._m0[idx_3][idx_3] = _264[idx_3];
    s_am_1._m0[0u][0u].x = u_am_1._m0[0u].c_0.x;
    s_am_1._m0[0u][0u][idx_3] = u_am_1._m0[0u].c_0[idx_3];
    s_am_1._m0[0u][idx_3].x = _278[idx_3].x;
    s_am_1._m0[0u][idx_3][idx_3] = _288[idx_3][idx_3];
    s_am_1._m0[idx_3][0u].x = u_am_1._m0[idx_3].c_0.x;
    s_am_1._m0[idx_3][0u][idx_3] = u_am_1._m0[idx_3].c_0[idx_3];
    s_am_1._m0[idx_3][idx_3].x = _305[idx_3].x;
    s_am_1._m0[idx_3][idx_3][idx_3] = _316[idx_3][idx_3];
    idx = 1;
    idx--;
    v = u_sasm_1._m0.a;
    _82 = StructWithMat[](StructWithMat(mat2(v[0].m_0, v[0].m_1)), StructWithMat(mat2(v[1].m_0, v[1].m_1)), StructWithMat(mat2(v[2].m_0, v[2].m_1)), StructWithMat(mat2(v[3].m_0, v[3].m_1)));
    v_2 = u_sasm_1._m0.a;
    _87 = StructWithMat[](StructWithMat(mat2(v_2[0].m_0, v_2[0].m_1)), StructWithMat(mat2(v_2[1].m_0, v_2[1].m_1)), StructWithMat(mat2(v_2[2].m_0, v_2[2].m_1)), StructWithMat(mat2(v_2[3].m_0, v_2[3].m_1)));
    mat2 _423 = mat2(u_sasm_1._m0.a[0u].m_0, u_sasm_1._m0.a[0u].m_1);
    mat2 _436 = mat2(u_sasm_1._m0.a[idx].m_0, u_sasm_1._m0.a[idx].m_1);
    mat2 _450 = mat2(u_sasm_1._m0.a[0u].m_0, u_sasm_1._m0.a[0u].m_1);
    mat2 _460 = mat2(u_sasm_1._m0.a[0u].m_0, u_sasm_1._m0.a[0u].m_1);
    mat2 _477 = mat2(u_sasm_1._m0.a[idx].m_0, u_sasm_1._m0.a[idx].m_1);
    mat2 _488 = mat2(u_sasm_1._m0.a[idx].m_0, u_sasm_1._m0.a[idx].m_1);
    s_sasm_1._m0 = StructWithArrayOfStructOfMat(_82);
    s_sasm_1._m0.a = _87;
    s_sasm_1._m0.a[0u].m = mat2(u_sasm_1._m0.a[0u].m_0, u_sasm_1._m0.a[0u].m_1);
    s_sasm_1._m0.a[idx].m = mat2(u_sasm_1._m0.a[idx].m_0, u_sasm_1._m0.a[idx].m_1);
    s_sasm_1._m0.a[0u].m[0u] = u_sasm_1._m0.a[0u].m_0;
    s_sasm_1._m0.a[0u].m[idx] = _423[idx];
    s_sasm_1._m0.a[idx].m[0u] = u_sasm_1._m0.a[idx].m_0;
    s_sasm_1._m0.a[idx].m[idx] = _436[idx];
    s_sasm_1._m0.a[0u].m[0u].x = u_sasm_1._m0.a[0u].m_0.x;
    s_sasm_1._m0.a[0u].m[0u][idx] = u_sasm_1._m0.a[0u].m_0[idx];
    s_sasm_1._m0.a[0u].m[idx].x = _450[idx].x;
    s_sasm_1._m0.a[0u].m[idx][idx] = _460[idx][idx];
    s_sasm_1._m0.a[idx].m[0u].x = u_sasm_1._m0.a[idx].m_0.x;
    s_sasm_1._m0.a[idx].m[0u][idx] = u_sasm_1._m0.a[idx].m_0[idx];
    s_sasm_1._m0.a[idx].m[idx].x = _477[idx].x;
    s_sasm_1._m0.a[idx].m[idx][idx] = _488[idx][idx];
}

