struct Inner {
    member: f32,
    member_1: array<f32, 2>,
}

struct S {
    member: f32,
    member_1: array<f32, 2>,
    member_2: Inner,
}

struct Pair {
    member: f32,
    member_1: f32,
}

struct Inner_1 {
    member: f32,
    member_1: array<f32, 2>,
}

struct S_1 {
    member: f32,
    member_1: array<f32, 2>,
    member_2: Inner_1,
}

struct Buf {
    member: S_1,
    member_1: array<f32, 2>,
    member_2: Pair,
    member_3: f32,
}

@group(0) @binding(0)
var<storage, read_write> buf: Buf;

fn main_1() {
    var local_s: S;
    var local_a: array<f32, 2>;
    var local_p: Pair;

    let _e6 = buf.member;
    local_s = S(_e6.member, array<f32, 2>(_e6.member_1[0], _e6.member_1[1]), Inner(_e6.member_2.member, array<f32, 2>(_e6.member_2.member_1[0], _e6.member_2.member_1[1])));
    let _e21 = buf.member_1;
    local_a = array<f32, 2>(_e21[0], _e21[1]);
    let _e26 = buf.member_2;
    local_p = _e26;
    let _e28 = local_s.member;
    let _e31 = local_s.member_1[1u];
    let _e35 = local_s.member_2.member_1[1u];
    let _e37 = local_a[1u];
    let _e39 = local_p.member_1;
    buf.member_3 = ((((_e28 + _e31) + _e35) + _e37) + _e39);
    return;
}

@compute @workgroup_size(1, 1, 1)
fn main() {
    main_1();
}
