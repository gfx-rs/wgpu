@compute @workgroup_size(1, 1)
fn main() {
    let idx = 2;
    // A `var`, so that the `unpack` calls are not constant expressions and
    // the backends still have to write them.
    var packed = 12u;
    _ = unpack4xI8(packed)[idx];
    _ = unpack4xU8(packed)[1];
}
