struct type_4 {
    member: vec4<f32>,
}

@group(0) @binding(0)
var<storage, read_write> global: type_4;
@group(0) @binding(1)
var global_1: texture_multisampled_2d<f32>;

fn function_() {
    var phi_22_: i32;
    var local: i32;

    phi_22_ = 0i;
    loop {
        let _e7 = phi_22_;
        local = _e7;
        if (_e7 < 3i) {
            continue;
        } else {
            break;
        }
        continuing {
            phi_22_ = (_e7 + 1i);
        }
    }
    let _e11 = local;
    let _e12 = textureLoad(global_1, vec2<i32>(0i, 0i), _e11);
    global.member = _e12;
    return;
}

@compute @workgroup_size(1, 1, 1)
fn main() {
    function_();
}
