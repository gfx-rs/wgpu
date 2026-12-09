enable f16;
enable wgpu_int16;

var<private> f: f32 = 1.5;
var<private> f2: vec2<f32> = vec2(1.5, -1.5);
var<private> h: f16 = 1.5h;
var<private> h3: vec3<f16> = vec3(1.5h, -1.5h, 40000.0h);

@compute @workgroup_size(1)
fn main() {
    let i_f = i16(f);
    let u_f = u16(f);
    let i_f2 = vec2<i16>(f2);
    let u_f2 = vec2<u16>(f2);
    let i_h = i16(h);
    let u_h = u16(h);
    let i_h3 = vec3<i16>(h3);
    let u_h3 = vec3<u16>(h3);
}
