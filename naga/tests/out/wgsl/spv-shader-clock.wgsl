enable wgpu_int64;
enable wgpu_shader_clock;

struct type_2 {
    member: vec2<u32>,
    member_1: u64,
}

@group(0) @binding(0)
var<storage, read_write> global: type_2;

fn function_() {
    let _e1 = readSubgroupClock();
    let _e2 = readSubgroupClock();
    let _e4 = readSubgroupClock();
    let _e12 = readSubgroupClock();
    global.member = (_e2 - _e1);
    global.member_1 = (((u64(_e12.y) << 32u) | u64(_e12.x)) - ((u64(_e4.y) << 32u) | u64(_e4.x)));
    return;
}

@compute @workgroup_size(1, 1, 1)
fn main() {
    function_();
}
