// A struct member named like a type shadows that type for later members in
// targets with C-like scoping, so the member needs to be renamed in output.
struct D {
    a: vec4f,
}

struct Uniforms {
    D: u32,
    j: array<D, 12>,
}

@group(0) @binding(0) var<uniform> u: Uniforms;

@compute @workgroup_size(1)
fn main() {
    let x = u.j[0].a.x + f32(u.D);
    if x < 0.0 {
        return;
    }
}
