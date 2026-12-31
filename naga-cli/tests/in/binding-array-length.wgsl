enable wgpu_binding_array;
struct Foo { far: array<i32> }
@group(0) @binding(0) var<storage, read> arr: binding_array<Foo>;
@compute @workgroup_size(1) fn main() { _ = arrayLength(&arr[0].far); }
