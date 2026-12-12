struct Flags {
    inner: vec2<bool>,
}

@group(0) @binding(0)
var<storage, read_write> output: array<u32>;

@compute @workgroup_size(1)
fn main() {
    let i = output[0];

    var four = vec4(false);
    four[i] = true;
    four[i + 1] = output[1] == 0;

    var flags: Flags;
    flags.inner[i] = four[i];

    // These are not affected: a constant index and a vector of integers.
    four[1] = true;
    var ints = vec3(0u);
    ints[i] = 1u;

    output[2] = u32(four.x) + u32(flags.inner.y) + ints.z;
}
