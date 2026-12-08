#version 310 es

precision highp float;
precision highp int;

struct GlobalConst {
    uint a;
    uvec3 b;
    int c;
};
struct AlignedWrapper {
    int value;
};
struct Baz {
    mat3x2 m;
};
struct MatCx2InArray {
    mat4x2 am[2];
};
struct AssignToMember {
    uint x;
};
struct S {
    int m;
};
struct Inner {
    int delicious;
};
struct Outer {
    Inner om_nom_nom;
    uint thing;
};
struct Baz_std140_ {
    vec2 m_0_;
    vec2 m_1_;
    vec2 m_2_;
};
struct mat4x2f32_std140_ {
    vec2 c_0_;
    vec2 c_1_;
    vec2 c_2_;
    vec2 c_3_;
};
struct MatCx2InArray_std140_ {
    mat4x2f32_std140_ am[2];
};
GlobalConst msl_padding_global_const = GlobalConst(0u, uvec3(0u, 0u, 0u), 0);

layout(std430) buffer Bar_block_0Vertex {
    mat4x3 _matrix;
    mat2x2 matrix_array[2];
    int atom;
    int atom_arr[10];
    uvec2 arr[2];
    AlignedWrapper data[];
} _group_0_binding_0_vs;

layout(std430) buffer type_13_block_1Vertex { ivec2 _group_0_binding_2_vs; };

layout(std140) uniform MatCx2InArray_std140_block_2Vertex { MatCx2InArray_std140_ _group_0_binding_3_vs; };


void main() {
    uint vi = uint(gl_VertexID);
    float foo = 0.0;
    int c2_[5] = int[5](0, 0, 0, 0, 0);
    int idx = 0;
    Baz t = Baz(mat3x2(0.0));
    int idx_1 = 0;
    MatCx2InArray t_1 = MatCx2InArray(mat4x2[2](mat4x2(0.0), mat4x2(0.0)));
    float local = 0.0;
    float a[5][10] = float[5][10](float[10](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), float[10](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), float[10](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), float[10](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), float[10](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
    float local_1 = 0.0;
    mat4x2f32_std140_ v[2] = mat4x2f32_std140_[2](mat4x2f32_std140_(vec2(0.0), vec2(0.0), vec2(0.0), vec2(0.0)), mat4x2f32_std140_(vec2(0.0), vec2(0.0), vec2(0.0), vec2(0.0)));
    mat4x2 local_2[2] = mat4x2[2](mat4x2(0.0), mat4x2(0.0));
    float baz_1 = foo;
    foo = 1.0;
    GlobalConst phony = msl_padding_global_const;
    idx = 1;
    t = Baz(mat3x2(vec2(1.0), vec2(2.0), vec2(3.0)));
    int _e14 = idx;
    idx = (_e14 - 1);
    int _e17 = idx;
    idx = (_e17 + 1);
    t.m = mat3x2(vec2(6.0), vec2(5.0), vec2(4.0));
    t.m[0] = vec2(9.0);
    int _e33 = idx;
    t.m[_e33] = vec2(90.0);
    t.m[0][1] = 10.0;
    int _e42 = idx;
    t.m[0][_e42] = 20.0;
    int _e45 = idx;
    t.m[_e45][1] = 30.0;
    int _e49 = idx;
    int _e51 = idx;
    t.m[_e49][_e51] = 40.0;
    idx_1 = 1;
    t_1 = MatCx2InArray(mat4x2[2](mat4x2(0.0), mat4x2(0.0)));
    int _e57 = idx_1;
    idx_1 = (_e57 - 1);
    mat4x2f32_std140_ _e61[2] = _group_0_binding_3_vs.am;
    v = _e61;
    mat4x2f32_std140_ _e63[2] = v;
    local_2 = mat4x2[2](mat4x2(_e63[0].c_0_, _e63[0].c_1_, _e63[0].c_2_, _e63[0].c_3_), mat4x2(_e63[1].c_0_, _e63[1].c_1_, _e63[1].c_2_, _e63[1].c_3_));
    int _e78 = idx_1;
    idx_1 = (_e78 + 1);
    t_1.am = mat4x2[2](mat4x2(0.0), mat4x2(0.0));
    t_1.am[0] = mat4x2(vec2(8.0), vec2(7.0), vec2(6.0), vec2(5.0));
    t_1.am[0][0] = vec2(9.0);
    int _e100 = idx_1;
    t_1.am[0][_e100] = vec2(90.0);
    t_1.am[0][0][1] = 10.0;
    int _e111 = idx_1;
    t_1.am[0][0][_e111] = 20.0;
    int _e115 = idx_1;
    t_1.am[0][_e115][1] = 30.0;
    int _e120 = idx_1;
    int _e122 = idx_1;
    t_1.am[0][_e120][_e122] = 40.0;
    mat4x3 _matrix = _group_0_binding_0_vs._matrix;
    uvec2 arr_1[2] = _group_0_binding_0_vs.arr;
    float b = _group_0_binding_0_vs._matrix[3u][0];
    int a_2 = _group_0_binding_0_vs.data[(uint(_group_0_binding_0_vs.data.length()) - 2u)].value;
    ivec2 c = _group_0_binding_2_vs;
    float _e152 = foo;
    local = _e152;
    float foo_value = local;
    c2_ = int[5](a_2, int(b), 3, 4, 5);
    c2_[(vi + 1u)] = 42;
    int value_1 = c2_[vi];
    a = float[5][10](float[10](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), float[10](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), float[10](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), float[10](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), float[10](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
    float _e168[5][10] = a;
    local_1 = _e168[4][9];
    gl_Position = vec4((_matrix * vec4(ivec4(value_1))), 2.0);
    gl_Position.yz = vec2(-gl_Position.y, gl_Position.z * 2.0 - gl_Position.w);
    return;
}

