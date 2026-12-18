var<workgroup> scalar: u32;
var<workgroup> vector: vec3<u32>;
var<workgroup> matrix: mat2x3<f32>;
var<workgroup> counter: atomic<u32>;
var<workgroup> values: array<u32, 4>;

@group(0) @binding(0) var<storage, read_write> output: array<u32>;

fn read_scalar() -> u32 {
    return scalar;
}

@compute @workgroup_size(8, 2)
fn main(@builtin(local_invocation_index) index: u32) {
    let before = scalar + vector.x + u32(matrix[0].x) + values[2];
    workgroupBarrier();
    if index == 0u {
        scalar = 42u;
        vector = vec3(42u);
        matrix = mat2x3(vec3(42.0), vec3(42.0));
        values[2] = 42u;
    }
    atomicAdd(&counter, 1u);
    workgroupBarrier();
    output[index] = before + read_scalar() + vector.x + u32(matrix[0].x) + values[2] + atomicLoad(&counter);
}
