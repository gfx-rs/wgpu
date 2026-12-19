//! Metal 4 terrain draws over wgpu-owned color, depth, and culling resources.

use crate::metal4_culling::{RenderBindings, render_bindings};
use metal_rust::metal::{
    IndexType, RenderStages, ResidencyAllocation, ResidencySetDescriptor, Size, Stages, Viewport,
};
use metal_rust::metal4::{ArgumentTable, RenderPassDescriptor};
use std::rc::Rc;

/// One page of GPU-generated indexed-indirect draws.
pub struct Page<'a> {
    pub vertices: &'a wgpu::Buffer,
    pub group: Option<&'a wgpu::BindGroup>,
    pub first: u32,
    pub count: u32,
}

struct PreparedPage {
    vertex: RenderBindings,
    fragment: Rc<RenderBindings>,
    first: u32,
    count: u32,
}

struct PreparedPipeline {
    pipeline: metal_rust::RenderPipelineState,
    state: wgpu::hal::metal::MetalRustRenderState,
    pages: Vec<PreparedPage>,
}

struct PreparedIcb {
    commands: metal_rust::metal::IndirectCommandBuffer,
    _container: metal_rust::Buffer,
    table: ArgumentTable,
    count: u32,
}

thread_local! {
    // The Metal-Rust state is thread-bound. Keep only the most recent logical
    // device and replace it after synchronous submissions have completed.
    static ICB_ENCODER: std::cell::RefCell<Option<(wgpu::Device, metal_rust::ComputePipelineState)>> = const { std::cell::RefCell::new(None) };
}

fn icb_encoder(
    device: &wgpu::Device,
    metal: &metal_rust::Device,
) -> Result<metal_rust::ComputePipelineState, String> {
    use metal_rust::metal4::{
        CompilerDescriptor, ComputePipelineDescriptor, LibraryDescriptor, LibraryFunctionDescriptor,
    };
    ICB_ENCODER.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some((cached_device, pipeline)) = cache.as_ref()
            && cached_device == device {
            return Ok(pipeline.clone());
        }
        let err = |e: metal_rust::Error| format!("{e:?}");
        let compiler = metal.new_mtl4_compiler(&CompilerDescriptor::new().map_err(err)?).map_err(err)?;
        let source = LibraryDescriptor::new().map_err(err)?;
        source.set_source("#include <metal_stdlib>\nusing namespace metal;\nstruct ICB { command_buffer commands [[id(0)]]; };\nstruct Draw { uint count; uint instances; uint first; int base_vertex; uint base_instance; };\nkernel void encode(device ICB& icb [[buffer(0)]], device const Draw* draws [[buffer(1)]], device const uint* indices [[buffer(2)]], uint i [[thread_position_in_grid]]) { Draw d = draws[i]; if (d.count > 0 && d.instances > 0) { render_command command(icb.commands, i); command.draw_indexed_primitives(primitive_type::triangle, d.count, indices + d.first, d.instances, d.base_vertex, d.base_instance); } }").map_err(err)?;
        let library = compiler.new_library(&source).map_err(err)?;
        let function = LibraryFunctionDescriptor::new().map_err(err)?;
        function.set_library(Some(&library)).map_err(err)?;
        function.set_name("encode").map_err(err)?;
        let descriptor = ComputePipelineDescriptor::new().map_err(err)?;
        descriptor.set_compute_function_descriptor(Some(&function.as_function_descriptor())).map_err(err)?;
        let pipeline = compiler.new_compute_pipeline(&descriptor, None, None).map_err(err)?;
        *cache = Some((device.clone(), pipeline.clone()));
        Ok(pipeline)
    })
}

/// Probe the Metal 4 compute pipeline and indirect command buffer needed by terrain.
pub fn icb_is_available(device: &wgpu::Device) -> bool {
    use metal_rust::metal::{IndirectCommandBufferDescriptor, IndirectCommandType};
    // SAFETY: this guard only borrows the live device for object creation.
    let Some(hal) = (unsafe { device.as_hal::<wgpu::hal::api::Metal>() }) else {
        return false;
    };
    let metal = hal.metal_rust_facade_device();
    let probe = || -> Result<(), String> {
        let err = |error: metal_rust::Error| format!("{error:?}");
        let _pipeline = icb_encoder(device, &metal)?;
        let desc = IndirectCommandBufferDescriptor::new().map_err(err)?;
        desc.set_command_types(IndirectCommandType::IndirectCommandTypeDrawIndexed)
            .map_err(err)?;
        desc.set_inherit_pipeline_state(true).map_err(err)?;
        desc.set_inherit_buffers(true).map_err(err)?;
        let _commands = metal
            .new_indirect_command_buffer(&desc, 1, metal_rust::ResourceOptions::default())
            .map_err(err)?;
        Ok(())
    };
    probe().is_ok()
}

/// Submit a wgpu producer and draw the GPU-culled terrain into its existing attachments.
///
/// # Safety
/// Every object must belong to `device`; all draw arguments and bindings must match the
/// pipelines. The producer must initialize all resources and store both attachments. Keep all
/// conflicting accesses ordered on `queue` after this call. Submitted native work and
/// its wgpu owners are retained until completion. CPU accesses require an explicit
/// completion wait; returning from this function only guarantees GPU scheduling.
pub unsafe fn draw_after_wgpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    producer: wgpu::CommandBuffer,
    color: &wgpu::TextureView,
    depth: &wgpu::TextureView,
    pipelines: &[&wgpu::RenderPipeline],
    group: &wgpu::BindGroup,
    indices: &wgpu::Buffer,
    draws: &wgpu::Buffer,
    origins: &wgpu::Buffer,
    pages: &[Page<'_>],
    use_icb: bool,
) -> Result<(), String> {
    let err = |e: metal_rust::Error| format!("{e:?}");
    let timing = std::env::var_os("SUNRISE_METAL4_TIMING")
        .is_some()
        .then(std::time::Instant::now);
    if !queue.belongs_to_device(device)
        || !indices.belongs_to_device(device)
        || !draws.belongs_to_device(device)
        || !origins.belongs_to_device(device)
        || pipelines
            .iter()
            .any(|pipeline| !pipeline.belongs_to_device(device))
    {
        return Err("terrain resource belongs to a different logical device".into());
    }
    if color.texture().sample_count() != 1
        || depth.texture().sample_count() != 1
        || depth.texture().format() != wgpu::TextureFormat::Depth32Float
    {
        return Err("unsupported terrain attachments".into());
    }
    crate::native_pending::enable(queue)?;
    let submission = queue.submit([producer]);
    let event = unsafe { device.submission_fence_as_hal::<wgpu::hal::api::Metal>() }
        .and_then(|fence| fence.metal_rust_submission_event());
    let event_wait = if let Some(event) = event {
        Some((event, submission.hal_fence_value()))
    } else {
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| format!("wgpu terrain producer failed: {e:?}"))?;
        None
    };
    let producer_done = timing.map(|_| std::time::Instant::now());
    let hal_device =
        unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.ok_or("Metal device unavailable")?;
    let metal = hal_device.metal_rust_facade_device();
    let color_native = {
        let view = unsafe { color.as_hal::<wgpu::hal::api::Metal>() }
            .ok_or("Metal color view unavailable")?;
        unsafe { hal_device.metal_rust_texture_view(&view) }.ok_or("foreign color view")?
    };
    let depth_native = {
        let view = unsafe { depth.as_hal::<wgpu::hal::api::Metal>() }
            .ok_or("Metal depth view unavailable")?;
        unsafe { hal_device.metal_rust_texture_view(&view) }.ok_or("foreign depth view")?
    };
    let import_buffer = |buffer: &wgpu::Buffer| -> Result<metal_rust::Buffer, String> {
        let hal = unsafe { buffer.as_hal::<wgpu::hal::api::Metal>() }
            .ok_or("Metal buffer unavailable")?;
        if !hal_device.interop_owns_buffer(&hal) {
            return Err("foreign Metal buffer".into());
        }
        unsafe { hal_device.metal_rust_buffer(&hal) }.map_err(|e| format!("{e:?}"))
    };
    let index_native = import_buffer(indices)?;
    let draws_native = import_buffer(draws)?;
    let residency = metal
        .new_residency_set(&ResidencySetDescriptor::new().map_err(err)?)
        .map_err(err)?;
    residency
        .add_allocations(&[
            ResidencyAllocation::Texture(&color_native),
            ResidencyAllocation::Texture(&depth_native),
            ResidencyAllocation::Buffer(&index_native),
            ResidencyAllocation::Buffer(&draws_native),
        ])
        .map_err(err)?;
    let mut prepared = Vec::with_capacity(pipelines.len());
    for pipeline in pipelines {
        let hal = unsafe { pipeline.as_hal::<wgpu::hal::api::Metal>() }
            .ok_or("Metal render pipeline unavailable")?;
        let native = unsafe { hal_device.metal_rust_render_pipeline(&hal) };
        let state = unsafe { hal_device.metal_rust_render_state(&hal) }
            .ok_or("unsupported render state")?;
        let vertex_slots = [
            hal.interop_vertex_buffer_slot(0).is_some(),
            hal.interop_vertex_buffer_slot(1).is_some(),
        ];
        drop(hal);
        let mut prepared_pages = Vec::with_capacity(pages.len());
        let mut shared_fragment = None::<Rc<RenderBindings>>;
        for page in pages {
            let mut groups = vec![(0, group)];
            if let Some(page_group) = page.group {
                groups.push((1, page_group));
            }
            let mut vertices = Vec::new();
            if vertex_slots[0] {
                vertices.push((0, page.vertices, 0, page.vertices.size()));
            }
            if vertex_slots[1] {
                vertices.push((1, origins, 0, origins.size()));
            }
            let vertex = unsafe {
                render_bindings(
                    device,
                    pipeline,
                    &groups,
                    &vertices,
                    wgpu::naga::ShaderStage::Vertex,
                )
            }?;
            vertex.add_to_residency(&residency)?;
            // Page-local storage is often vertex-only. In that case every page
            // uses the same fragment resources, so retain and bind one table.
            let fragment_is_shared = if let Some(page_group) = page.group {
                let guard = unsafe { page_group.as_hal::<wgpu::hal::api::Metal>() }
                    .ok_or("Metal page bind group unavailable")?;
                unsafe { guard.interop_render_resources(wgpu::naga::ShaderStage::Fragment) }
                    .ok_or("unsupported page bind group")?
                    .is_empty()
            } else {
                true
            };
            let fragment = if fragment_is_shared {
                if let Some(fragment) = &shared_fragment {
                    Rc::clone(fragment)
                } else {
                    let fragment = Rc::new(unsafe {
                        render_bindings(
                            device,
                            pipeline,
                            &[(0, group)],
                            &[],
                            wgpu::naga::ShaderStage::Fragment,
                        )
                    }?);
                    fragment.add_to_residency(&residency)?;
                    shared_fragment = Some(Rc::clone(&fragment));
                    fragment
                }
            } else {
                let fragment = Rc::new(unsafe {
                    render_bindings(
                        device,
                        pipeline,
                        &groups,
                        &[],
                        wgpu::naga::ShaderStage::Fragment,
                    )
                }?);
                fragment.add_to_residency(&residency)?;
                fragment
            };
            prepared_pages.push(PreparedPage {
                vertex,
                fragment,
                first: page.first,
                count: page.count,
            });
        }
        prepared.push(PreparedPipeline {
            pipeline: native,
            state,
            pages: prepared_pages,
        });
    }
    let icb_encoder = if use_icb {
        use metal_rust::metal::{
            ArgumentDescriptor, BindingAccess, DataType, IndirectCommandBufferDescriptor,
            IndirectCommandType,
        };
        use metal_rust::metal4::ArgumentTableDescriptor;
        let encoder = icb_encoder(device, &metal)?;
        let icb_descriptor = IndirectCommandBufferDescriptor::new().map_err(err)?;
        icb_descriptor
            .set_command_types(IndirectCommandType::IndirectCommandTypeDrawIndexed)
            .map_err(err)?;
        icb_descriptor
            .set_inherit_pipeline_state(true)
            .map_err(err)?;
        icb_descriptor.set_inherit_buffers(true).map_err(err)?;
        let argument = ArgumentDescriptor::new().map_err(err)?;
        argument.set_index(0).map_err(err)?;
        argument
            .set_data_type(DataType::DataTypeIndirectCommandBuffer)
            .map_err(err)?;
        argument
            .set_access(BindingAccess::BindingAccessReadWrite)
            .map_err(err)?;
        let argument_encoder = metal.new_argument_encoder(&[argument]).map_err(err)?;
        // Each render pass gets its own ICB. Reusing an ICB across the opaque
        // and cutout pipelines caused opaque terrain to disappear on Apple M6.
        let mut icbs = Vec::with_capacity(prepared.len());
        for _ in &prepared {
            let mut page_icbs = Vec::with_capacity(pages.len());
            for page in pages {
                if page.count == 0 {
                    page_icbs.push(None);
                    continue;
                }
                let end = u64::from(page.first)
                    .checked_add(u64::from(page.count))
                    .and_then(|n| n.checked_mul(20))
                    .ok_or("ICB draw range overflow")?;
                if end > draws.size() {
                    return Err("ICB draw range exceeds arguments buffer".into());
                }
                let commands = metal
                    .new_indirect_command_buffer(
                        &icb_descriptor,
                        page.count as usize,
                        metal_rust::ResourceOptions::default(),
                    )
                    .map_err(err)?;
                let container = metal
                    .new_buffer(
                        argument_encoder.encoded_length().map_err(err)?,
                        metal_rust::ResourceOptions::SHARED,
                    )
                    .map_err(err)?;
                argument_encoder
                    .set_argument_buffer(&container, 0)
                    .map_err(err)?;
                argument_encoder
                    .set_indirect_command_buffer(Some(&commands), 0)
                    .map_err(err)?;
                let mut table_descriptor = ArgumentTableDescriptor::new();
                table_descriptor.set_max_buffer_bind_count(3).map_err(err)?;
                let table = metal
                    .new_mtl4_argument_table(&table_descriptor)
                    .map_err(err)?;
                table.set_buffer(&container, 0, 0).map_err(err)?;
                table
                    .set_buffer(
                        &draws_native,
                        usize::try_from(u64::from(page.first) * 20)
                            .map_err(|_| "ICB arguments offset overflow")?,
                        1,
                    )
                    .map_err(err)?;
                table.set_buffer(&index_native, 0, 2).map_err(err)?;
                residency
                    .add_allocations(&[
                        ResidencyAllocation::IndirectCommandBuffer(&commands),
                        ResidencyAllocation::Buffer(&container),
                    ])
                    .map_err(err)?;
                page_icbs.push(Some(PreparedIcb {
                    commands,
                    _container: container,
                    table,
                    count: page.count,
                }));
            }
            icbs.push(page_icbs);
        }
        Some((encoder, icbs))
    } else {
        None
    };
    drop(hal_device);
    residency.commit().map_err(err)?;
    let preparation_done = timing.map(|_| std::time::Instant::now());
    let native_queue = metal.new_mtl4_command_queue().map_err(err)?;
    native_queue.add_residency_set(&residency).map_err(err)?;
    if let Some((event, value)) = &event_wait {
        native_queue.wait_for_event(event, *value).map_err(err)?;
    }
    let allocator = metal.new_mtl4_command_allocator().map_err(err)?;
    let mut command = metal
        .new_mtl4_command_buffer()
        .map_err(err)?
        .begin(&allocator, None)
        .map_err(err)?;
    let icb_fence = if let Some((encoder, icbs)) = &icb_encoder {
        let fence = metal.new_fence().map_err(err)?;
        let reset = command.compute_encoder().map_err(err)?;
        for icb in icbs.iter().flatten().flatten() {
            reset
                .reset_commands(&icb.commands, 0..icb.count as usize)
                .map_err(err)?;
        }
        reset.update_fence(&fence, Stages::StageBlit).map_err(err)?;
        reset.end().map_err(err)?;
        let compute = command.compute_encoder().map_err(err)?;
        compute
            .wait_for_fence(&fence, Stages::StageDispatch)
            .map_err(err)?;
        compute.set_compute_pipeline_state(encoder).map_err(err)?;
        let threads = encoder.execution_width().max(1);
        for icb in icbs.iter().flatten().flatten() {
            compute.set_argument_table(Some(&icb.table)).map_err(err)?;
            compute
                .dispatch_threads(
                    Size::new(icb.count as usize, 1, 1),
                    Size::new(threads, 1, 1),
                )
                .map_err(err)?;
        }
        compute
            .update_fence(&fence, Stages::StageDispatch)
            .map_err(err)?;
        compute.end().map_err(err)?;
        Some(fence)
    } else {
        None
    };
    let pass = RenderPassDescriptor::new().map_err(err)?;
    pass.set_color_attachment_load(0, &color_native)
        .map_err(err)?;
    pass.set_depth32_attachment_load(&depth_native)
        .map_err(err)?;
    let render = command.render_encoder(&pass, None).map_err(err)?;
    if let Some(fence) = &icb_fence {
        render
            .wait_for_fence(fence, Stages::StageVertex)
            .map_err(err)?;
    }
    render
        .set_viewport(Viewport::new(
            0.0,
            0.0,
            f64::from(color.texture().width()),
            f64::from(color.texture().height()),
            0.0,
            1.0,
        ))
        .map_err(err)?;
    for (pass_index, pass) in prepared.iter().enumerate() {
        render
            .set_render_pipeline_state(&pass.pipeline)
            .map_err(err)?;
        render.set_cull_mode(pass.state.cull_mode).map_err(err)?;
        render
            .set_front_facing_winding(pass.state.front_winding)
            .map_err(err)?;
        render
            .set_triangle_fill_mode(pass.state.fill_mode)
            .map_err(err)?;
        if let Some(clip) = pass.state.depth_clip {
            render.set_depth_clip_mode(clip).map_err(err)?;
        }
        render
            .set_depth_stencil_state(pass.state.depth_stencil.as_ref())
            .map_err(err)?;
        if let Some((bias, slope, clamp)) = pass.state.depth_bias {
            render.set_depth_bias(bias, slope, clamp).map_err(err)?;
        }
        for (page_index, page) in pass.pages.iter().enumerate() {
            render
                .set_argument_table(Some(&page.vertex.table), RenderStages::RenderStageVertex)
                .map_err(err)?;
            render
                .set_argument_table(
                    Some(&page.fragment.table),
                    RenderStages::RenderStageFragment,
                )
                .map_err(err)?;
            if let Some((_, icbs)) = &icb_encoder {
                if let Some(icb) = &icbs[pass_index][page_index] {
                    render
                        .execute_commands(&icb.commands, 0..icb.count as usize)
                        .map_err(err)?;
                }
                continue;
            }
            for draw in page.first
                ..page
                    .first
                    .checked_add(page.count)
                    .ok_or("draw count overflow")?
            {
                render
                    .draw_indexed_primitives_indirect(
                        metal_rust::PrimitiveType::Triangle,
                        IndexType::IndexTypeUInt32,
                        &index_native,
                        0..usize::try_from(indices.size()).map_err(|_| "index size overflow")?,
                        &draws_native,
                        usize::try_from(u64::from(draw) * 20)
                            .map_err(|_| "indirect offset overflow")?,
                    )
                    .map_err(err)?;
            }
        }
    }
    render.end().map_err(err)?;
    let command = command.end().map_err(err)?;
    let encoded = timing.map(|_| std::time::Instant::now());
    let completion = metal.new_shared_event().map_err(err)?;
    let submitted = native_queue.submit(vec![command], None).map_err(err)?;
    crate::native_pending::retain(
        submitted,
        (
            native_queue.clone(),
            allocator,
            residency,
            prepared,
            icb_encoder,
            icb_fence,
            color_native,
            depth_native,
            index_native,
            draws_native,
            color.clone(),
            depth.clone(),
            indices.clone(),
            draws.clone(),
            origins.clone(),
            group.clone(),
            pipelines.iter().map(|p| (*p).clone()).collect::<Vec<_>>(),
            pages
                .iter()
                .map(|p| (p.vertices.clone(), p.group.cloned()))
                .collect::<Vec<_>>(),
        ),
    );
    native_queue
        .signal_event(&completion.as_event(), 1)
        .map_err(err)?;
    crate::native_pending::gate(device, queue, completion)?;
    if let (Some(start), Some(producer_done), Some(preparation_done), Some(encoded)) =
        (timing, producer_done, preparation_done, encoded)
    {
        static SAMPLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAMPLES
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .is_multiple_of(240)
        {
            eprintln!(
                "Metal 4 terrain timing: producer_handoff={:.3}ms prepare={:.3}ms encode={:.3}ms submit_and_wait={:.3}ms pipelines={} pages={}",
                (producer_done - start).as_secs_f64() * 1000.0,
                (preparation_done - producer_done).as_secs_f64() * 1000.0,
                (encoded - preparation_done).as_secs_f64() * 1000.0,
                encoded.elapsed().as_secs_f64() * 1000.0,
                pipelines.len(),
                pages.len()
            );
        }
    }
    Ok(())
}
