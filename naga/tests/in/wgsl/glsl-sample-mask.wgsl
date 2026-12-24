struct FragmentOutput {
    @builtin(sample_mask) sample_mask: u32,
    @location(0) color: vec4<f32>,
}

@fragment
fn main(
    @builtin(sample_index) sample_index: u32,
    @builtin(sample_mask) sample_mask: u32,
) -> FragmentOutput {
    let mask = sample_mask & (1u << sample_index);
    return FragmentOutput(mask, vec4<f32>(1.0));
}

@fragment
fn mask_only(@builtin(sample_mask) sample_mask: u32) -> @builtin(sample_mask) u32 {
    return sample_mask & 0xfffffffeu;
}
