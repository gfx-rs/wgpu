// Cooperative Matrix Multiplication Example
//
// This shader demonstrates using cooperative matrix operations to perform
// matrix multiplication: C = A * B + C
//
// The matrices are stored in row-major order in storage buffers.
// Each workgroup cooperatively loads tiles of A and B, multiplies them,
// and accumulates the result into C.

enable wgpu_cooperative_matrix;

// Matrix dimensions (8x8 tiles)
const TILE_SIZE: u32 = 8u;

@group(0) @binding(0)
var<storage, read> matrix_a: array<f32>;

@group(0) @binding(1)
var<storage, read> matrix_b: array<f32>;

@group(0) @binding(2)
var<storage, read_write> matrix_c: array<f32>;

// Dimensions passed as uniforms: M, N, K for C[M,N] = A[M,K] * B[K,N]
@group(0) @binding(3)
var<uniform> dimensions: vec4<u32>; // x=M, y=N, z=K, w=stride

// Separate from `matrix_c`: a workgroup may have several subgroups, each of which
// loads and stores the whole tile, and none may load what another has stored.
@group(0) @binding(4)
var<storage, read> matrix_c_in: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(workgroup_id) workgroup_id: vec3<u32>) {
    let M = dimensions.x;
    let N = dimensions.y;
    let K = dimensions.z;
    let stride = dimensions.w;

    // Each workgroup handles one 8x8 tile of the output matrix C
    let tile_row = workgroup_id.x * TILE_SIZE;
    let tile_col = workgroup_id.y * TILE_SIZE;

    // Load the C tile (accumulator)
    let c_offset = tile_row * stride + tile_col;
    var c_tile = coopLoadT<coop_mat8x8<f32, C>>(&matrix_c_in[c_offset], stride);

    // Iterate over K dimension in tiles
    for (var k: u32 = 0u; k < K; k += TILE_SIZE) {
        // Load A tile: rows [tile_row, tile_row+8), cols [k, k+8)
        let a_offset = tile_row * K + k;
        let a_tile = coopLoadT<coop_mat8x8<f32, A>>(&matrix_a[a_offset], K);

        // Load B tile: rows [k, k+8), cols [tile_col, tile_col+8)
        let b_offset = k * stride + tile_col;
        let b_tile = coopLoadT<coop_mat8x8<f32, B>>(&matrix_b[b_offset], stride);

        // Multiply and accumulate: C += A * B
        c_tile = coopMultiplyAdd(a_tile, b_tile, c_tile);
    }

    // Store the result back to C
    coopStoreT(c_tile, &matrix_c[c_offset], stride);
}
