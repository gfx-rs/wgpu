enable f16;

var<private> f: f32 = 1.5f;
var<private> f2_: vec2<f32> = vec2<f32>(1.5f, -1.5f);
var<private> h: f16 = 1.5h;
var<private> h3_: vec3<f16> = vec3<f16>(1.5h, -1.5h, 40000h);

@compute @workgroup_size(1, 1, 1)
fn main() {
    let _e1 = f;
    let i_f = i16(_e1);
    let _e4 = f;
    let u_f = u16(_e4);
    let _e7 = f2_;
    let i_f2_ = vec2<i16>(_e7);
    let _e10 = f2_;
    let u_f2_ = vec2<u16>(_e10);
    let _e13 = h;
    let i_h = i16(_e13);
    let _e16 = h;
    let u_h = u16(_e16);
    let _e19 = h3_;
    let i_h3_ = vec3<i16>(_e19);
    let _e22 = h3_;
    let u_h3_ = vec3<u16>(_e22);
    return;
}
