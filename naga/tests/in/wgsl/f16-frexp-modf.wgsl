// `frexp` and `modf` on `f16` values.
// The exponent of `frexp` is an `i32`, also for `f16`.
enable f16;

@group(0) @binding(0)
var<storage, read_write> out_f16: array<f16>;
@group(0) @binding(1)
var<storage, read_write> out_i32: array<i32>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) i: u32) {
    let x = f16(i) + 1.5h;
    let a = frexp(x);
    let b = frexp(vec2(x, 2.0h));
    let c = frexp(vec3(x, 2.0h, 3.0h));
    let d = frexp(vec4(x, 2.0h, 3.0h, 4.0h));
    out_f16[0] = a.fract + b.fract.x + c.fract.y + d.fract.z;
    out_i32[0] = a.exp + b.exp.x + c.exp.y + d.exp.z;

    let e = modf(x);
    let f = modf(vec2(x, 2.5h));
    let g = modf(vec3(x, 2.5h, 3.5h));
    let h = modf(vec4(x, 2.5h, 3.5h, 4.5h));
    out_f16[1] = e.fract + f.whole.x + g.fract.y + h.whole.z;
}
