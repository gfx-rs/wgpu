enable f16;
enable wgpu_int16;

// No declared type here is 16 bits wide, only the casts are.
@group(0) @binding(0)
var<storage, read_write> out: array<u32>;

@compute @workgroup_size(1)
fn cast_int(@builtin(local_invocation_index) idx: u32) {
    out[0] = u32(u16(idx));
    out[1] = u32(i16(idx));
}

@compute @workgroup_size(1)
fn cast_float(@builtin(local_invocation_index) idx: u32) {
    out[0] = u32(f16(idx));
}
