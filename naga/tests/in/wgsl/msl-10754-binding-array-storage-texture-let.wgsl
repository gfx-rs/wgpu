enable wgpu_binding_array;

@group(0) @binding(0)
var t_read: binding_array<texture_storage_2d<rgba32float, read>, 5>;
@group(0) @binding(1)
var t_write: binding_array<texture_storage_2d<rgba32float, write>, 5>;
@group(0) @binding(2)
var t_read_write: binding_array<texture_storage_2d<r32float, read_write>, 5>;

fn load(image: texture_storage_2d<rgba32float, read>, pixel: vec2<u32>) -> vec4<f32> {
    return textureLoad(image, pixel);
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let src = t_read[id.z];
    let dst = t_write[1u];
    let rw = t_read_write[2];
    textureStore(dst, id.xy, load(src, id.xy));
    textureStore(rw, id.xy, textureLoad(rw, id.xy));
}
