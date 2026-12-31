// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct type_2 {
    float inner[2];
};
struct Inner {
    float member;
    type_2 member_1;
};
struct S {
    float member;
    type_2 member_1;
    Inner member_2;
};
struct Pair {
    float member;
    float member_1;
};
struct type_3 {
    float inner[2];
};
struct Inner_1 {
    float member;
    char _pad1[12];
    type_3 member_1;
};
struct S_1 {
    float member;
    char _pad1[12];
    type_3 member_1;
    Inner_1 member_2;
};
struct Buf {
    S_1 member;
    type_3 member_1;
    Pair member_2;
    char _pad3[8];
    float member_3;
};

void main_1(
    device Buf& buf
) {
    S local_s = {};
    type_2 local_a = {};
    Pair local_p = {};
    S_1 _e6 = buf.member;
    local_s = S {_e6.member, type_2 {{_e6.member_1.inner[0], _e6.member_1.inner[1]}}, Inner {_e6.member_2.member, type_2 {{_e6.member_2.member_1.inner[0], _e6.member_2.member_1.inner[1]}}}};
    type_3 _e21 = buf.member_1;
    local_a = type_2 {{_e21.inner[0], _e21.inner[1]}};
    Pair _e26 = buf.member_2;
    local_p = _e26;
    float _e28 = local_s.member;
    float _e31 = local_s.member_1.inner[1u];
    float _e35 = local_s.member_2.member_1.inner[1u];
    float _e37 = local_a.inner[1u];
    float _e39 = local_p.member_1;
    buf.member_3 = (((_e28 + _e31) + _e35) + _e37) + _e39;
    return;
}

kernel void main_(
  device Buf& buf [[user(fake0)]]
) {
    main_1(buf);
}
