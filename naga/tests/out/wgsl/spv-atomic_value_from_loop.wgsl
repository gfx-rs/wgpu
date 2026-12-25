struct type_2 {
    member: atomic<u32>,
}

@group(0) @binding(0)
var<storage, read_write> global: type_2;

fn function_() {
    var phi_15_: u32;
    var local: u32;

    phi_15_ = 0u;
    loop {
        let _e5 = phi_15_;
        local = _e5;
        if (_e5 < 4u) {
            continue;
        } else {
            break;
        }
        continuing {
            phi_15_ = (_e5 + 1u);
        }
    }
    let _e10 = local;
    let _e11 = atomicAdd((&global.member), _e10);
    return;
}

@compute @workgroup_size(1, 1, 1)
fn main() {
    function_();
}
