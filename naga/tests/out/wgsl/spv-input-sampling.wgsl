var<private> a_1: vec2<f32>;
var<private> b_1: vec2<f32>;
var<private> c_1: vec2<f32>;
var<private> color: vec4<f32>;

fn main_1() {
    let _e4 = a_1;
    let _e5 = b_1;
    let _e6 = (_e4 + _e5);
    let _e7 = c_1;
    color = vec4<f32>(_e6.x, _e6.y, _e7.x, _e7.y);
    return;
}

@fragment
fn main(@location(0) @interpolate(perspective, centroid) a: vec2<f32>, @location(1) @interpolate(perspective, sample) b: vec2<f32>, @location(2) c: vec2<f32>) -> @location(0) vec4<f32> {
    a_1 = a;
    b_1 = b;
    c_1 = c;
    main_1();
    let _e7 = color;
    return _e7;
}
