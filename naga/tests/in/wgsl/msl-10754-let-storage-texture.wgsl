enable wgpu_binding_array;

@group(0) @binding(0)
var textures_read: binding_array<texture_storage_2d<rgba32float, read>, 4>;
@group(0) @binding(1)
var textures_write: binding_array<texture_storage_2d<rgba32float, write>, 4>;
@group(0) @binding(2)
var textures_read_write: binding_array<texture_storage_2d<r32float, read_write>, 4>;

fn copy(index: u32, pixel: vec2<u32>) {
    let src = textures_read[index];
    let dst = textures_write[1];
    let rw = textures_read_write[2];
    textureStore(dst, pixel, textureLoad(src, pixel));
    textureStore(rw, pixel, textureLoad(rw, pixel));
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    copy(id.z, id.xy);
}
