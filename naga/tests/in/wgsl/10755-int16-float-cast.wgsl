enable f16;
enable wgpu_int16;

var<private> f: f32 = 1.5;
var<private> f2: vec2<f32> = vec2(1.5, -1.5);
var<private> h: f16 = 1.5h;
var<private> h3: vec3<f16> = vec3(1.5h, -1.5h, 40000.0h);

@compute @workgroup_size(1)
fn main() {
    var i_f = i16(f);
    var u_f = u16(f);
    var i_f2 = vec2<i16>(f2);
    var u_f2 = vec2<u16>(f2);
    var i_h = i16(h);
    var u_h = u16(h);
    var i_h3 = vec3<i16>(h3);
    var u_h3 = vec3<u16>(h3);
}
