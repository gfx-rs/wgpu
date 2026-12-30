struct type_1 {
    @size(16) inner: f32,
}

struct S {
    @size(16) a: f32,
    b: array<type_1, 4>,
}

fn f(x: ptr<function, f32>) {
    let _e1 = (*x);
    (*x) = (_e1 + 1f);
    return;
}

fn g(x_1: ptr<function, f32>) {
    (*x_1) = 2f;
    return;
}

fn h(v: ptr<function, vec2<f32>>) {
    let _e1 = (*v);
    (*v) = (_e1 + vec2(1f));
    return;
}

fn main_1() {
    var s: S;
    var local: f32;
    var local_1: f32;
    var local_2: f32;
    var i: i32 = 1i;
    var local_3: f32;
    var v_1: vec4<f32> = vec4(0f);
    var local_4: f32;
    var m: mat2x2<f32> = mat2x2<f32>(vec2<f32>(1f, 0f), vec2<f32>(0f, 1f));
    var local_5: vec2<f32>;

    s.a = 0f;
    s.b[2i].inner = 0f;
    let _e8 = s.a;
    local = _e8;
    f((&local));
    let _e10 = local;
    s.a = _e10;
    let _e14 = s.b[2i].inner;
    local_1 = _e14;
    f((&local_1));
    let _e16 = local_1;
    s.b[2i].inner = _e16;
    g((&local_2));
    let _e19 = local_2;
    s.a = _e19;
    let _e22 = i;
    let _e25 = s.b[_e22].inner;
    local_3 = _e25;
    f((&local_3));
    let _e27 = local_3;
    s.b[_e22].inner = _e27;
    let _e32 = v_1.x;
    local_4 = _e32;
    f((&local_4));
    let _e34 = local_4;
    v_1.x = _e34;
    let _e43 = m[0i];
    local_5 = _e43;
    h((&local_5));
    let _e45 = local_5;
    m[0i] = _e45;
    return;
}

@fragment
fn main() {
    main_1();
    return;
}
