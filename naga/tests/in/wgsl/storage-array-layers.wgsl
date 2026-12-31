@group(0) @binding(0) var image: texture_storage_2d_array<rgba8unorm, write>;

@compute @workgroup_size(1)
fn main() {
    let layers = textureNumLayers(image);
    textureStore(image, vec2<i32>(0), layers - 1u, vec4<f32>(1.0));
}
