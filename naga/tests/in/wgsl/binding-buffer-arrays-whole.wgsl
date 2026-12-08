// Loading and storing whole elements of binding arrays of buffers.
enable wgpu_binding_array;

struct Region {
    a: f32,
    b: f32,
}

@group(0) @binding(0)
var<storage, read> regions: binding_array<Region>;
@group(0) @binding(1)
var<storage, read_write> regions_rw: binding_array<Region>;

var<private> region: Region;

struct FragmentIn {
    @location(0) @interpolate(flat) index: u32,
}

@fragment
fn main(fragment_in: FragmentIn) -> @location(0) vec4<f32> {
    let index = fragment_in.index;
    region = regions[index];
    let first = regions[0];
    regions_rw[index] = first;
    regions_rw[1] = region;
    return vec4<f32>(region.a, region.b, first.a, first.b);
}
