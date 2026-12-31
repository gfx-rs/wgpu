@group(0) @binding(0) var<storage, read_write> o: u32;
@compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i: u32) { let x = i + 1u; o = x; }
