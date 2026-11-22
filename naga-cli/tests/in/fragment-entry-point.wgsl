struct V { @builtin(position) p: vec4<f32>, @location(0) a: vec4<f32>, @location(1) b: vec4<f32> }
@vertex fn vs() -> V { return V(vec4(0.0), vec4(1.0), vec4(2.0)); }
@fragment fn fs(@location(0) a: vec4<f32>) -> @location(0) vec4<f32> { return a; }
