@group(0) @binding(0) var<uniform> flag: u32;
@group(0) @binding(1) var<storage, read_write> output: atomic<u32>;

var<workgroup> shared_flag: u32;

@compute @workgroup_size(64)
fn in_entry_point(@builtin(local_invocation_id) local_id: vec3<u32>) {
    if local_id.x == 0u {
        shared_flag = 0xffffffffu;
    }
    workgroupBarrier();

    if local_id.x == 0u {
        shared_flag = flag;
    }

    if workgroupUniformLoad(&shared_flag) != 0u {
        return;
    }

    atomicAdd(&output, 1u);
}

fn count_unless_flagged(local_index: u32) {
    if local_index == 0u {
        shared_flag = 0xffffffffu;
    }
    workgroupBarrier();

    if local_index == 0u {
        shared_flag = flag;
    }

    if workgroupUniformLoad(&shared_flag) != 0u {
        return;
    }

    atomicAdd(&output, 1u);
}

@compute @workgroup_size(64)
fn in_helper_function(@builtin(local_invocation_id) local_id: vec3<u32>) {
    count_unless_flagged(local_id.x);
}
