var<private> global: u32;
var<private> global_1: u32;
var<private> global_2: u32;
var<private> global_3: u32;

fn function_() {
    let _e6 = global_2;
    let _e7 = global_3;
    let _e10 = subgroupBallot(((_e7 & 1u) == 1u));
    let _e11 = subgroupBallot(true);
    let _e13 = subgroupAll((_e7 != 0u));
    let _e15 = subgroupAny((_e7 == 0u));
    let _e16 = subgroupAdd(_e7);
    let _e17 = subgroupMul(_e7);
    let _e18 = subgroupMin(_e7);
    let _e19 = subgroupMax(_e7);
    let _e20 = subgroupAnd(_e7);
    let _e21 = subgroupOr(_e7);
    let _e22 = subgroupXor(_e7);
    let _e23 = subgroupExclusiveAdd(_e7);
    let _e24 = subgroupExclusiveMul(_e7);
    let _e25 = subgroupInclusiveAdd(_e7);
    let _e26 = subgroupInclusiveMul(_e7);
    let _e27 = subgroupBroadcastFirst(_e7);
    let _e28 = subgroupBroadcast(_e7, 4u);
    let _e31 = subgroupShuffle(_e7, ((_e6 - 1u) - _e7));
    let _e32 = subgroupShuffleDown(_e7, 1u);
    let _e33 = subgroupShuffleUp(_e7, 1u);
    let _e35 = subgroupShuffleXor(_e7, (_e6 - 1u));
    return;
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(num_subgroups) param: u32, @builtin(subgroup_id) param_1: u32, @builtin(subgroup_size) param_2: u32, @builtin(subgroup_invocation_id) param_3: u32) {
    global = param;
    global_1 = param_1;
    global_2 = param_2;
    global_3 = param_3;
    function_();
}
