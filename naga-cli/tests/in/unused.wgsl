fn double(x: f32) -> f32 { return x * 2.0; }
fn unused() {}
@compute @workgroup_size(1) fn main() { _ = double(1.0); }
