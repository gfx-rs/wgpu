enable wgpu_shader_clock;

@group(0) @binding(0)
var<storage, read_write> output: array<u32>;

fn elapsed(start: vec2<u32>, end: vec2<u32>) -> u32 {
    return (end.x - start.x);
}

@compute @workgroup_size(1, 1, 1)
fn compute() {
    let _e0 = readSubgroupClock();
    let _e5 = output[1];
    output[0] = (_e5 * 3u);
    let _e8 = readSubgroupClock();
    let _e11 = elapsed(_e0, _e8);
    output[2] = _e11;
    return;
}

@compute @workgroup_size(1, 1, 1)
fn nested(@builtin(local_invocation_index) index: u32) {
    if (index == 0u) {
        let _e5 = readSubgroupClock();
        output[0] = _e5.y;
        return;
    } else {
        return;
    }
}

@fragment
fn fragment() -> @location(0) vec2<u32> {
    let _e0 = readSubgroupClock();
    let _e1 = readSubgroupClock();
    return _e1;
}
