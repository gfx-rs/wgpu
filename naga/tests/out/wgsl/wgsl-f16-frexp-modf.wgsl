enable f16;

@group(0) @binding(0)
var<storage, read_write> out_f16_: array<f16>;
@group(0) @binding(1)
var<storage, read_write> out_i32_: array<i32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) i: u32) {
    let x = (f16(i) + 1.5h);
    let a = frexp(x);
    let b = frexp(vec2<f16>(x, 2h));
    let c = frexp(vec3<f16>(x, 2h, 3h));
    let d = frexp(vec4<f16>(x, 2h, 3h, 4h));
    out_f16_[0] = (((a.fract + b.fract.x) + c.fract.y) + d.fract.z);
    out_i32_[0] = (((a.exp + b.exp.x) + c.exp.y) + d.exp.z);
    let e = modf(x);
    let f = modf(vec2<f16>(x, 2.5h));
    let g = modf(vec3<f16>(x, 2.5h, 3.5h));
    let h = modf(vec4<f16>(x, 2.5h, 3.5h, 4.5h));
    out_f16_[1] = (((e.fract + f.whole.x) + g.fract.y) + h.whole.z);
    return;
}
