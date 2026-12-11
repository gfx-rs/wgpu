enable primitive_index;

struct Input {
    @builtin(position) position: vec4<f32>,
    @builtin(primitive_index) index: u32,
}

@fragment
fn direct(@builtin(primitive_index) index: u32) -> @location(0) vec4<u32> {
    return vec4(index, 0, 0, 0);
}

@fragment
fn in_struct(input: Input) -> @location(0) vec4<u32> {
    return vec4(input.index, 0, 0, 0);
}
