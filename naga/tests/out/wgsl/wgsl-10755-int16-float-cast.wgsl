enable f16;
enable wgpu_int16;

var<private> f: f32 = 1.5f;
var<private> f2_: vec2<f32> = vec2<f32>(1.5f, -1.5f);
var<private> h: f16 = 1.5h;
var<private> h3_: vec3<f16> = vec3<f16>(1.5h, -1.5h, 40000h);

@compute @workgroup_size(1, 1, 1)
fn main() {
    var i_f: i16;
    var u_f: u16;
    var i_f2_: vec2<i16>;
    var u_f2_: vec2<u16>;
    var i_h: i16;
    var u_h: u16;
    var i_h3_: vec3<i16>;
    var u_h3_: vec3<u16>;

    let _e1 = f;
    i_f = i16(_e1);
    let _e5 = f;
    u_f = u16(_e5);
    let _e9 = f2_;
    i_f2_ = vec2<i16>(_e9);
    let _e13 = f2_;
    u_f2_ = vec2<u16>(_e13);
    let _e17 = h;
    i_h = i16(_e17);
    let _e21 = h;
    u_h = u16(_e21);
    let _e25 = h3_;
    i_h3_ = vec3<i16>(_e25);
    let _e29 = h3_;
    u_h3_ = vec3<u16>(_e29);
    return;
}
