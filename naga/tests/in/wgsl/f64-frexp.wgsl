// The exponent of `frexp` on `f64` operands is `i32`.
enable wgpu_f64;

@group(0) @binding(0)
var<storage, read_write> fracts: array<f64, 4>;

@group(0) @binding(1)
var<storage, read_write> exps: array<i32, 4>;

@compute @workgroup_size(1)
fn main() {
    let x = fracts[0];
    let a = frexp(x);
    let b = frexp(vec2(x));
    let c = frexp(vec3(x));
    let d = frexp(vec4(x));
    fracts[0] = a.fract;
    fracts[1] = b.fract.x;
    fracts[2] = c.fract.y;
    fracts[3] = d.fract.z;
    exps[0] = a.exp;
    exps[1] = b.exp.x;
    exps[2] = c.exp.y;
    exps[3] = d.exp.z;
}
