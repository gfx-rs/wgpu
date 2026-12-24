enable wgpu_shader_clock;

@group(0) @binding(0)
var<storage, read_write> output: array<u32>;

fn elapsed(start: vec2<u32>, end: vec2<u32>) -> u32 {
    return end.x - start.x;
}

@compute @workgroup_size(1)
fn compute() {
    let start = readSubgroupClock();
    output[0] = output[1] * 3u;
    let end = readSubgroupClock();
    output[2] = elapsed(start, end);
}

@compute @workgroup_size(1)
fn nested(@builtin(local_invocation_index) index: u32) {
    // The clock read is nested, so its extension must still be requested.
    if index == 0u {
        output[0] = readSubgroupClock().y;
    }
}

@fragment
fn fragment() -> @location(0) vec2<u32> {
    _ = readSubgroupClock();
    return readSubgroupClock();
}
