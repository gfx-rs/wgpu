@compute @workgroup_size(1, 1, 1)
fn main() {
    var packed: u32 = 12u;

    let _e3 = packed;
    let phony = unpack4xI8(_e3)[2i];
    let _e6 = packed;
    let phony_1 = unpack4xU8(_e6).y;
    return;
}
