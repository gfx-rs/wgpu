// language: metal1.2
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size1;
};

struct GlobalConst {
    uint a;
    char _pad1[12];
    metal::packed_uint3 b;
    int c;
};
struct AlignedWrapper {
    int value;
    char _pad1[4];
};
struct type_6 {
    metal::float2x2 inner[2];
};
struct type_8 {
    metal::atomic_int inner[10];
};
struct type_10 {
    metal::uint2 inner[2];
};
typedef AlignedWrapper type_11[1];
struct Bar {
    metal::float4x3 _matrix;
    type_6 matrix_array;
    metal::atomic_int atom;
    type_8 atom_arr;
    char _pad4[4];
    type_10 arr;
    type_11 data;
    char _pad6[8];
};
struct Baz {
    metal::float3x2 m;
};
struct type_15 {
    metal::float4x2 inner[2];
};
struct MatCx2InArray {
    type_15 am;
};
struct type_16 {
    float inner[10];
};
struct type_17 {
    type_16 inner[5];
};
struct type_19 {
    int inner[5];
};
struct type_20 {
    metal::float4 inner[2];
};
struct AssignToMember {
    uint x;
};
struct type_21 {
    uint inner[4];
};
struct type_23 {
    bool inner[1];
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
int naga_f2i32(float value) {
    return static_cast<int>(metal::clamp(value, -2147483600.0, 2147483500.0));
}


struct foo_vertInput {
};
struct foo_vertOutput {
    metal::float4 member [[position]];
};
vertex foo_vertOutput foo_vert(
  uint vi [[vertex_id]]
, device Bar const& bar [[buffer(0)]]
, device metal::int2 const& qux [[buffer(2)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(24)]]
) {
    GlobalConst msl_padding_global_const = GlobalConst {0u, {}, metal::uint3(0u, 0u, 0u), 0};
    float foo = 0.0;
    type_19 c2_ = {};
    int idx = {};
    Baz t = {};
    int idx_1 = {};
    MatCx2InArray t_1 = {};
    float local = {};
    type_17 a = {};
    float local_1 = {};
    float baz_1 = foo;
    foo = 1.0;
    GlobalConst phony = msl_padding_global_const;
    idx = 1;
    t = Baz {metal::float3x2(metal::float2(1.0), metal::float2(2.0), metal::float2(3.0))};
    int _e14 = idx;
    idx = as_type<int>(as_type<uint>(_e14) - as_type<uint>(1));
    int _e17 = idx;
    idx = as_type<int>(as_type<uint>(_e17) + as_type<uint>(1));
    t.m = metal::float3x2(metal::float2(6.0), metal::float2(5.0), metal::float2(4.0));
    t.m[0] = metal::float2(9.0);
    int _e33 = idx;
    t.m[_e33] = metal::float2(90.0);
    t.m[0].y = 10.0;
    int _e42 = idx;
    t.m[0][_e42] = 20.0;
    int _e45 = idx;
    t.m[_e45].y = 30.0;
    int _e49 = idx;
    int _e51 = idx;
    t.m[_e49][_e51] = 40.0;
    idx_1 = 1;
    t_1 = MatCx2InArray {type_15 {}};
    int _e57 = idx_1;
    idx_1 = as_type<int>(as_type<uint>(_e57) - as_type<uint>(1));
    int _e60 = idx_1;
    idx_1 = as_type<int>(as_type<uint>(_e60) + as_type<uint>(1));
    t_1.am = type_15 {};
    t_1.am.inner[0] = metal::float4x2(metal::float2(8.0), metal::float2(7.0), metal::float2(6.0), metal::float2(5.0));
    t_1.am.inner[0][0] = metal::float2(9.0);
    int _e82 = idx_1;
    t_1.am.inner[0][_e82] = metal::float2(90.0);
    t_1.am.inner[0][0].y = 10.0;
    int _e93 = idx_1;
    t_1.am.inner[0][0][_e93] = 20.0;
    int _e97 = idx_1;
    t_1.am.inner[0][_e97].y = 30.0;
    int _e102 = idx_1;
    int _e104 = idx_1;
    t_1.am.inner[0][_e102][_e104] = 40.0;
    metal::float4x3 _matrix = bar._matrix;
    type_10 arr_1 = bar.arr;
    float b = bar._matrix[3u].x;
    int a_2 = bar.data[(1 + (_buffer_sizes.size1 - 160 - 8) / 8) - 2u].value;
    metal::int2 c = qux;
    float _e134 = foo;
    local = _e134;
    float foo_value = local;
    c2_ = type_19 {{a_2, naga_f2i32(b), 3, 4, 5}};
    c2_.inner[vi + 1u] = 42;
    int value_1 = c2_.inner[vi];
    a = type_17 {};
    type_17 _e150 = a;
    local_1 = _e150.inner[4].inner[9];
    return foo_vertOutput { metal::float4(_matrix * static_cast<metal::float4>(metal::int4(value_1)), 2.0) };
}


struct foo_fragOutput {
    metal::float4 member_1 [[color(0)]];
};
fragment foo_fragOutput foo_frag(
  device Bar& bar [[buffer(0)]]
, device metal::int2& qux [[buffer(2)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(24)]]
) {
    bar._matrix[1].z = 1.0;
    bar._matrix = metal::float4x3(metal::float3(0.0), metal::float3(1.0), metal::float3(2.0), metal::float3(3.0));
    bar.arr = type_10 {{metal::uint2(0u), metal::uint2(1u)}};
    bar.data[1].value = 1;
    qux = metal::int2 {};
    return foo_fragOutput { metal::float4(0.0) };
}


kernel void foo_compute(
) {
    uint val = {};
    type_20 arr = {};
    AssignToMember s1_ = {};
    type_21 a1_ = {};
    uint local_2 = {};
    uint local_3 = {};
    bool value = {};
    type_23 a_1 = {};
    bool local_4 = {};
    S s = {};
    int local_5 = {};
    int local_6 = {};
    Outer thing = {};
    Inner inner = {};
    int delishus = {};
    int local_7 = {};
    val = 33u;
    arr = type_20 {{metal::float4(6.0), metal::float4(7.0)}};
    val = 42u;
    arr = type_20 {{metal::float4(1.0), metal::float4(2.0)}};
    s1_ = AssignToMember {};
    a1_ = type_21 {};
    local_2 = uint {};
    local_3 = uint {};
    s1_.x = 10u;
    uint _e22 = s1_.x;
    local_2 = _e22;
    a1_.inner[1] = 10u;
    uint _e27 = a1_.inner[1];
    local_3 = _e27;
    value = true;
    bool _e38 = value;
    a_1 = type_23 {};
    a_1 = type_23 {{_e38}};
    bool _e42 = a_1.inner[0];
    local_4 = _e42;
    s = S {42};
    int _e49 = s.m;
    local_5 = _e49;
    if (Outer {}.thing != static_cast<uint>(Outer {}.om_nom_nom.delicious)) {
    }
    local_6 = Outer {}.om_nom_nom.delicious;
    thing = Outer {};
    inner = Inner {};
    delishus = int {};
    Inner _e65 = thing.om_nom_nom;
    inner = _e65;
    int _e68 = inner.delicious;
    delishus = _e68;
    uint _e71 = thing.thing;
    int _e72 = delishus;
    if (_e71 != static_cast<uint>(_e72)) {
    }
    int _e77 = thing.om_nom_nom.delicious;
    local_7 = _e77;
    return;
}
