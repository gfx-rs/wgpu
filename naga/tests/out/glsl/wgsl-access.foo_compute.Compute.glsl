#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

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

void main() {
    uint val = 0u;
    vec4 arr[2] = vec4[2](vec4(0.0), vec4(0.0));
    AssignToMember s1_ = AssignToMember(0u);
    uint a1_[4] = uint[4](0u, 0u, 0u, 0u);
    uint local_3 = 0u;
    uint local_4 = 0u;
    bool value = false;
    bool a_1[1] = bool[1](false);
    bool local_5 = false;
    S s = S(0);
    int local_6 = 0;
    int local_7 = 0;
    Outer thing = Outer(Inner(0), 0u);
    Inner inner = Inner(0);
    int delishus = 0;
    int local_8 = 0;
    val = 33u;
    arr = vec4[2](vec4(6.0), vec4(7.0));
    val = 42u;
    arr = vec4[2](vec4(1.0), vec4(2.0));
    s1_ = AssignToMember(0u);
    a1_ = uint[4](0u, 0u, 0u, 0u);
    local_3 = 0u;
    local_4 = 0u;
    s1_.x = 10u;
    uint _e22 = s1_.x;
    local_3 = _e22;
    a1_[1] = 10u;
    uint _e27 = a1_[1];
    local_4 = _e27;
    value = true;
    bool _e38 = value;
    a_1 = bool[1](false);
    a_1 = bool[1](_e38);
    bool _e42 = a_1[0];
    local_5 = _e42;
    s = S(42);
    int _e49 = s.m;
    local_6 = _e49;
    if ((Outer(Inner(0), 0u).thing != uint(Outer(Inner(0), 0u).om_nom_nom.delicious))) {
    }
    local_7 = Outer(Inner(0), 0u).om_nom_nom.delicious;
    thing = Outer(Inner(0), 0u);
    inner = Inner(0);
    delishus = 0;
    Inner _e65 = thing.om_nom_nom;
    inner = _e65;
    int _e68 = inner.delicious;
    delishus = _e68;
    uint _e71 = thing.thing;
    int _e72 = delishus;
    if ((_e71 != uint(_e72))) {
    }
    int _e77 = thing.om_nom_nom.delicious;
    local_8 = _e77;
    return;
}

