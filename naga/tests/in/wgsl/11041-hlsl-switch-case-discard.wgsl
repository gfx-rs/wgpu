// A `switch` case that ends with `discard` still needs a `break` in HLSL.

@fragment
fn default_discards(@location(0) @interpolate(flat) selector: u32) -> @location(0) vec4<f32> {
    var c = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    switch selector {
        case 1u: {
            c = vec4<f32>(1.0, 0.0, 0.0, 1.0);
        }
        default: {
            discard;
        }
    }
    return c;
}

@fragment
fn case_discards(@location(0) @interpolate(flat) selector: u32) -> @location(0) vec4<f32> {
    var c = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    switch selector {
        case 1u, 2u: {
            c.x = 1.0;
            discard;
        }
        case 3u: {
            return c;
        }
        default: {
            c.y = 1.0;
        }
    }
    return c;
}
