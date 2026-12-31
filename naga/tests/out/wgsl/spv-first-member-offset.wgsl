struct Block {
    @size(16) _naga_pad: u32,
    color: vec4<f32>,
    scale: f32,
}

var<immediate> block: Block;
var<private> output: vec4<f32>;

fn main_1() {
    var copy: Block;

    let _e4 = block.color;
    let _e6 = block.scale;
    let _e7 = (_e4 * _e6);
    copy = Block(0u, _e7, _e6);
    output = _e7;
    return;
}

@fragment
fn main() -> @location(0) vec4<f32> {
    main_1();
    let _e1 = output;
    return _e1;
}
