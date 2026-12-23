//! Event-ordered asynchronous handoff of the renderer's private culling buffers to Metal 4.

use super::gpu_culling::GpuCulling;

#[cfg(test)]
pub(super) fn has_packed_fragment_pipeline(pipeline: &wgpu::RenderPipeline) -> bool {
    // SAFETY: the live pipeline is only inspected while the HAL guard is held.
    unsafe { pipeline.as_hal::<wgpu::hal::api::Metal>() }.is_some_and(|pipeline| {
        pipeline
            .interop_resource_buffer_slot(wgpu::naga::ShaderStage::Vertex)
            .is_some()
            && pipeline
                .interop_resource_buffer_slot(wgpu::naga::ShaderStage::Fragment)
                .is_some()
    })
}

pub(super) fn draw<'a>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    producer: wgpu::CommandBuffer,
    color: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    pipelines: &[&wgpu::RenderPipeline],
    group: &wgpu::BindGroup,
    indices: &wgpu::Buffer,
    culling: &'a GpuCulling,
    arena: &'a super::arena::Arena,
    page_group: impl Fn(u32) -> Option<&'a wgpu::BindGroup>,
    use_icb: bool,
) -> Result<(), String> {
    static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static REPORTED_ICB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let (draws, origins, pages) = culling.metal4_draw_inputs(arena, page_group);
    // SAFETY: these are the active renderer's resources, the producer stores the attachments,
    // and the bridge gates subsequent queue submissions on native completion.
    unsafe {
        sunrise_metalfx::metal4_terrain::draw_after_wgpu(
            device, queue, producer, color, depth, pipelines, group, indices, draws, origins,
            &pages, use_icb,
        )
    }?;
    if use_icb && !REPORTED_ICB.swap(true, std::sync::atomic::Ordering::Relaxed) {
        log::info!("Sunrise renderer: Metal-Rust Metal 4 GPU-generated ICB terrain draw completed");
    }
    if !REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        log::info!("Sunrise renderer: Metal-Rust Metal 4 terrain indirect draw completed");
    }
    Ok(())
}

pub(super) fn execute(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    producer: wgpu::CommandBuffer,
    culling: &GpuCulling,
) -> Result<(), String> {
    static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let (buffers, stages) = culling.metal4_inputs().ok_or("culling was not prepared")?;
    // SAFETY: these are the renderer's private, live resources from this
    // device. The producer initializes and uploads them; the bridge waits for
    // that submission on the GPU and gates subsequent wgpu submissions. The render thread exclusively
    // owns these buffers during the handoff and submits later uses on the same queue.
    unsafe {
        sunrise_metalfx::metal4_culling::execute_after_wgpu(
            device, queue, producer, &buffers, &stages,
        )
    }?;
    if !REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        log::info!("Sunrise renderer: Metal-Rust Metal 4 terrain culling completed");
    }
    Ok(())
}
