use wgpu::{TextureUsages, TextureUses};
use wgpu_test::GpuTestInitializer;

mod export;
mod vulkan;

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.extend([
        vulkan::VULKAN_IMPORT_RGBA_SINGLE_FD,
        //vulkan::VULKAN_IMPORT_RGBA_MULTI_FD,
        vulkan::VULKAN_IMPORT_NV12_SINGLE_FD,
        vulkan::VULKAN_IMPORT_NV12_MULTI_FD,
    ]);
}

fn hal_descriptor(desc: &wgpu::TextureDescriptor) -> wgpu::hal::TextureDescriptor<'static> {
    let mut usage = TextureUses::empty();
    for (from, to) in [
        (TextureUsages::COPY_SRC, TextureUses::COPY_SRC),
        (TextureUsages::COPY_DST, TextureUses::COPY_DST),
        (TextureUsages::TEXTURE_BINDING, TextureUses::RESOURCE),
    ] {
        if desc.usage.contains(from) {
            usage |= to;
        }
    }
    wgpu::hal::TextureDescriptor {
        label: None,
        size: desc.size,
        mip_level_count: desc.mip_level_count,
        sample_count: desc.sample_count,
        dimension: desc.dimension,
        format: desc.format,
        usage,
        memory_flags: wgpu::hal::MemoryFlags::empty(),
        view_formats: Vec::new(),
        texture_binding_view_dimension: None,
        start_in_host_copy_state: false,
    }
}
