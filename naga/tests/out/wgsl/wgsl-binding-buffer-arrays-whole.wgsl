enable wgpu_binding_array;

struct Region {
    a: f32,
    b: f32,
}

struct RegionRw {
    a: f32,
    b: f32,
}

struct FragmentIn {
    @location(0) @interpolate(flat) index: u32,
}

@group(0) @binding(0)
var<storage> regions: binding_array<Region>;
@group(0) @binding(1)
var<storage, read_write> regions_rw: binding_array<RegionRw>;
var<private> region: Region;

@fragment
fn main(fragment_in: FragmentIn) -> @location(0) vec4<f32> {
    let index = fragment_in.index;
    let _e5 = regions[index];
    region = _e5;
    let first = regions[0];
    let second = regions_rw[2];
    regions_rw[index] = RegionRw(first.a, first.b);
    regions_rw[1] = second;
    let _e21 = region.a;
    let _e24 = region.b;
    return vec4<f32>(_e21, _e24, (first.a + second.a), (first.b + second.b));
}
