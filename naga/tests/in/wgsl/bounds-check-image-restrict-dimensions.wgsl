@group(0) @binding(0)
var image_1d: texture_1d<f32>;

fn test_textureDimensions_1d(level: i32) -> u32 {
   return textureDimensions(image_1d, level);
}

@group(0) @binding(1)
var image_2d: texture_2d<f32>;

fn test_textureDimensions_2d(level: i32) -> vec2<u32> {
   return textureDimensions(image_2d, level);
}

@group(0) @binding(2)
var image_2d_array: texture_2d_array<f32>;

fn test_textureDimensions_2d_array(level: i32) -> vec2<u32> {
   return textureDimensions(image_2d_array, level);
}

@group(0) @binding(3)
var image_cube: texture_cube<f32>;

fn test_textureDimensions_cube(level: i32) -> vec2<u32> {
   return textureDimensions(image_cube, level);
}

@group(0) @binding(4)
var image_cube_array: texture_cube_array<f32>;

fn test_textureDimensions_cube_array(level: i32) -> vec2<u32> {
   return textureDimensions(image_cube_array, level);
}

@group(0) @binding(5)
var image_3d: texture_3d<f32>;

fn test_textureDimensions_3d(level: i32) -> vec3<u32> {
   return textureDimensions(image_3d, level);
}

@group(0) @binding(6)
var image_depth_2d: texture_depth_2d;

fn test_textureDimensions_depth_2d(level: i32) -> vec2<u32> {
   return textureDimensions(image_depth_2d, level);
}

@fragment
fn fragment_shader() -> @location(0) vec4<f32> {
    test_textureDimensions_1d(0);
    test_textureDimensions_2d(0);
    test_textureDimensions_2d_array(0);
    test_textureDimensions_cube(0);
    test_textureDimensions_cube_array(0);
    test_textureDimensions_3d(0);
    test_textureDimensions_depth_2d(0);

    return vec4<f32>(0.,0.,0.,0.);
}
