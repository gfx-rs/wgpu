enable wgpu_binding_array;

struct Region {
    a: f32,
    b: f32,
}

struct FragmentIn {
    @location(0) @interpolate(flat) index: u32,
}

@group(0) @binding(0)
var<storage> regions: binding_array<Region>;
@group(0) @binding(1)
var<storage, read_write> regions_rw: binding_array<Region>;
var<private> region: Region;

@fragment
fn main(fragment_in: FragmentIn) -> @location(0) vec4<f32> {
    let index = fragment_in.index;
    let _e5 = regions[index];
    region = _e5;
    let first = regions[0];
    regions_rw[index] = first;
    let _e14 = region;
    regions_rw[1] = _e14;
    let _e17 = region.a;
    let _e20 = region.b;
    return vec4<f32>(_e17, _e20, first.a, first.b);
}
