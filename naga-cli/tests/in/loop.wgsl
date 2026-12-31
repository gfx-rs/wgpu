@compute @workgroup_size(1) fn main() {
    var i = 0;
    loop {
        if i == 4 { break; }
        i++;
    }
}
