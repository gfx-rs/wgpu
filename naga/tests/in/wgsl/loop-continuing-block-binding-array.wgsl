enable wgpu_binding_array;

// `tex` holds a handle, so it can't be declared ahead of the loop. The
// continuing block accesses the binding array again, and so needs the unnamed
// load of `i` that the body captured.
@group(0) @binding(0) var textures: binding_array<texture_2d<f32>, 4>;
@group(0) @binding(10) var<storage, read_write> sum: f32;

@compute @workgroup_size(1)
fn main() {
    var i = 0;
    loop {
        let tex = textures[i];
        i += 1;
        continuing {
            sum += textureLoad(tex, vec2<i32>(), 0).x;
            break if i == 4;
        }
    }
}
