//! Metal 4 compute execution for wgpu-owned terrain-culling resources.

use metal_rust::ResourceOptions;
use metal_rust::metal::{ResidencyAllocation, ResidencySetDescriptor, Size, Stages};
use metal_rust::metal4::{ArgumentTable, ArgumentTableDescriptor};

/// Whether the Metal 4 culling path is enabled. Set the environment variable to
/// `0` to request the ordinary wgpu path for diagnostics.
pub fn requested() -> bool {
    enabled_setting(std::env::var_os("SUNRISE_EXPERIMENTAL_METAL4_CULLING").as_deref())
}

fn enabled_setting(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|value| value == "1")
}

/// Only the Metal backend can provide the native objects used by this path.
pub fn requested_for_backend(backend: wgpu::Backend) -> bool {
    backend_is_eligible(requested(), backend)
}

fn backend_is_eligible(requested: bool, backend: wgpu::Backend) -> bool {
    requested && backend == wgpu::Backend::Metal
}

/// Probe the actual wgpu device for the Metal 4 objects used by the executor.
pub fn is_available(device: &wgpu::Device) -> bool {
    // SAFETY: the HAL guard is only used to retain the live native device.
    let Some(hal) = (unsafe { device.as_hal::<wgpu::hal::api::Metal>() }) else {
        return false;
    };
    let metal = hal.metal_rust_facade_device();
    let probe = || -> Result<(), metal_rust::Error> {
        use metal_rust::metal::{PixelFormat, TextureDescriptor, TextureUsage};
        use metal_rust::metal4::RenderPassDescriptor;
        // Vertex attributes use high-numbered Metal buffer slots, not just the
        // low slots used by the culling compute pipeline.
        let mut table = ArgumentTableDescriptor::new();
        table.set_max_buffer_bind_count(31)?;
        table.set_max_texture_bind_count(16)?;
        table.set_max_sampler_state_bind_count(16)?;
        let _table = metal.new_mtl4_argument_table(&table)?;
        let _queue = metal.new_mtl4_command_queue()?;
        let allocator = metal.new_mtl4_command_allocator()?;
        let _fence = metal.new_fence()?;
        let _residency = metal.new_residency_set(&ResidencySetDescriptor::new()?)?;
        let color = metal.new_texture(&TextureDescriptor::new_2d(
            PixelFormat::RGBA8_UNORM,
            1,
            1,
            ResourceOptions::PRIVATE,
            TextureUsage::RENDER_TARGET,
        )?)?;
        let depth = metal.new_texture(&TextureDescriptor::new_2d(
            PixelFormat::DEPTH32_FLOAT,
            1,
            1,
            ResourceOptions::PRIVATE,
            TextureUsage::RENDER_TARGET,
        )?)?;
        let pass = RenderPassDescriptor::new()?;
        pass.set_color_attachment_load(0, &color)?;
        pass.set_depth32_attachment_load(&depth)?;
        let mut command = metal.new_mtl4_command_buffer()?.begin(&allocator, None)?;
        let compute = command.compute_encoder()?;
        compute.end()?;
        let render = command.render_encoder(&pass, None)?;
        render.end()?;
        // Only test native object creation and encoding; do not submit or read
        // the intentionally uninitialized probe attachments.
        let _finished = command.end()?;
        Ok(())
    };
    probe().is_ok()
}

/// One compute pipeline and the number of workgroups to dispatch.
pub struct Stage<'a> {
    pub pipeline: &'a wgpu::ComputePipeline,
    pub groups: [u32; 3],
}

/// A render-stage argument table and the retained allocations it references.
/// Keep the originating wgpu owners alive until the submitted GPU work completes.
pub struct RenderBindings {
    pub table: ArgumentTable,
    resources: Vec<wgpu::hal::metal::MetalRustBindGroupResource>,
    vertices: Vec<metal_rust::Buffer>,
    sizes: Option<metal_rust::Buffer>,
    fragment_resources: Option<metal_rust::Buffer>,
}

impl RenderBindings {
    /// Adds all GPU allocations referenced by this table to a residency set.
    pub fn add_to_residency(
        &self,
        residency: &metal_rust::metal::ResidencySet,
    ) -> Result<(), String> {
        use wgpu::hal::metal::MetalRustBindGroupResource as R;
        for resource in &self.resources {
            match resource {
                R::Buffer { buffer, .. } => {
                    residency.add_allocations(&[ResidencyAllocation::Buffer(buffer)])
                }
                R::Texture { texture, .. } => {
                    residency.add_allocations(&[ResidencyAllocation::Texture(texture)])
                }
                R::Sampler { .. } => continue,
            }
            .map_err(|e| format!("{e:?}"))?;
        }
        for buffer in self
            .vertices
            .iter()
            .chain(self.sizes.iter())
            .chain(self.fragment_resources.iter())
        {
            residency
                .add_allocations(&[ResidencyAllocation::Buffer(buffer)])
                .map_err(|e| format!("{e:?}"))?;
        }
        Ok(())
    }
}

/// Imports wgpu render resources into a Metal 4 argument table for one shader stage.
/// Vertex ranges are `(wgpu slot, buffer, byte offset, byte length)`.
///
/// # Safety
/// All resources must be initialized and compatible with the pipeline. Keep the original wgpu
/// owners alive through GPU completion and synchronize external work with every wgpu access.
/// The caller must ensure no concurrent mutation of any resource while this table is in use.
pub unsafe fn render_bindings(
    device: &wgpu::Device,
    pipeline: &wgpu::RenderPipeline,
    groups: &[(u32, &wgpu::BindGroup)],
    vertex_buffers: &[(u32, &wgpu::Buffer, u64, u64)],
    stage: wgpu::naga::ShaderStage,
) -> Result<RenderBindings, String> {
    use wgpu::hal::metal::MetalRustBindGroupResource as R;
    use wgpu::naga::back::msl::BindSamplerTarget;
    let err = |e: metal_rust::Error| format!("{e:?}");
    if !pipeline.belongs_to_device(device)
        || groups
            .iter()
            .any(|(_, group)| !group.belongs_to_device(device))
        || vertex_buffers
            .iter()
            .any(|(_, buffer, _, _)| !buffer.belongs_to_device(device))
    {
        return Err("render resource belongs to a different logical device".into());
    }
    if stage != wgpu::naga::ShaderStage::Vertex && stage != wgpu::naga::ShaderStage::Fragment {
        return Err("unsupported render stage".into());
    }
    if stage != wgpu::naga::ShaderStage::Vertex && !vertex_buffers.is_empty() {
        return Err("vertex buffers can only be bound to the vertex stage".into());
    }
    let hal_device =
        unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.ok_or("Metal device unavailable")?;
    let hal_pipeline = unsafe { pipeline.as_hal::<wgpu::hal::api::Metal>() }
        .ok_or("Metal render pipeline unavailable")?;
    let metal = hal_device.metal_rust_facade_device();
    let packed_slot = hal_pipeline.interop_resource_buffer_slot(stage);
    let mut resources = Vec::new();
    let mut buffer_bindings = Vec::new();
    let mut texture_bindings = Vec::new();
    let mut sampler_bindings = Vec::new();
    for &(group_index, group) in groups {
        if groups
            .iter()
            .filter(|(index, _)| *index == group_index)
            .count()
            != 1
        {
            return Err("duplicate bind group index".into());
        }
        let guard = unsafe { group.as_hal::<wgpu::hal::api::Metal>() }
            .ok_or("Metal bind group unavailable")?;
        let imported = unsafe { hal_device.metal_rust_render_bindings(&guard, stage) }
            .ok_or("unsupported bind group or foreign Metal device")?;
        for resource in imported {
            let binding = match &resource {
                R::Buffer { binding, .. }
                | R::Texture { binding, .. }
                | R::Sampler { binding, .. } => *binding,
            };
            let Some(target) = hal_pipeline.interop_binding(stage, group_index, binding) else {
                continue;
            };
            if packed_slot.is_some() && target.mutable && matches!(resource, R::Texture { .. }) {
                return Err(
                    "writable textures are not supported in packed fragment resources".into(),
                );
            }
            let index = resources.len();
            match &resource {
                R::Buffer { dynamic_index, .. } => {
                    if dynamic_index.is_some() {
                        return Err("dynamic bind offsets are not supported".into());
                    }
                    buffer_bindings.push((
                        index,
                        u32::from(target.buffer.ok_or("buffer slot missing")?),
                        group_index,
                    ));
                }
                R::Texture { .. } => texture_bindings.push((
                    index,
                    u32::from(target.texture.ok_or("texture slot missing")?),
                )),
                R::Sampler { .. } => match target.sampler.as_ref() {
                    Some(BindSamplerTarget::Resource(slot)) => {
                        sampler_bindings.push((index, u32::from(*slot)))
                    }
                    _ => return Err("inline or missing sampler slot".into()),
                },
            }
            resources.push(resource);
        }
    }
    let mut vertices = Vec::new();
    let mut vertex_slots = Vec::new();
    for &(slot, buffer, offset, length) in vertex_buffers {
        if offset
            .checked_add(length)
            .is_none_or(|end| end > buffer.size())
            || length == 0
        {
            return Err("invalid vertex buffer range".into());
        }
        let native_slot = hal_pipeline
            .interop_vertex_buffer_slot(slot)
            .ok_or("vertex slot missing")?;
        let hal = unsafe { buffer.as_hal::<wgpu::hal::api::Metal>() }
            .ok_or("Metal vertex buffer unavailable")?;
        if !hal_device.interop_owns_buffer(&hal) {
            return Err("foreign Metal vertex buffer".into());
        }
        vertices.push(unsafe { hal_device.metal_rust_buffer(&hal) }.map_err(|e| format!("{e:?}"))?);
        vertex_slots.push((native_slot, offset, length));
    }
    let sizes_info = hal_pipeline.interop_sizes(stage);
    let mut size_bytes = Vec::new();
    if let Some((_, storage, vertex)) = &sizes_info {
        for &(group, binding, element) in storage {
            if element != 0 {
                return Err("binding arrays are not supported".into());
            }
            let size = buffer_bindings
                .iter()
                .find_map(|(index, _, g)| match &resources[*index] {
                    R::Buffer {
                        binding: b,
                        size: Some(size),
                        ..
                    } if *g == group && *b == binding => Some(*size),
                    _ => None,
                })
                .ok_or("storage buffer size missing")?;
            size_bytes.extend_from_slice(&u32::try_from(size).unwrap_or(u32::MAX).to_ne_bytes());
        }
        for slot in vertex {
            let length = vertex_slots
                .iter()
                .find(|(index, _, _)| index == slot)
                .ok_or("vertex buffer size missing")?
                .2;
            size_bytes.extend_from_slice(&u32::try_from(length).unwrap_or(u32::MAX).to_ne_bytes());
        }
    }
    let sizes = if size_bytes.is_empty() {
        None
    } else {
        let buffer = metal
            .new_buffer(size_bytes.len(), ResourceOptions::SHARED)
            .map_err(err)?;
        buffer.write(0, &size_bytes).map_err(err)?;
        Some(buffer)
    };
    let fragment_resources = if packed_slot.is_some()
        && (!texture_bindings.is_empty() || !sampler_bindings.is_empty())
    {
        use metal_rust::metal::{ArgumentDescriptor, BindingAccess, DataType};
        let mut descriptions = Vec::new();
        for &(index, slot) in &texture_bindings {
            let R::Texture { texture, .. } = &resources[index] else {
                return Err("invalid texture".into());
            };
            let desc = ArgumentDescriptor::new().map_err(err)?;
            desc.set_index((slot * 2) as usize).map_err(err)?;
            desc.set_data_type(DataType::DataTypeTexture).map_err(err)?;
            desc.set_texture_type(texture.texture_type().map_err(err)?)
                .map_err(err)?;
            desc.set_access(BindingAccess::BindingAccessReadOnly)
                .map_err(err)?;
            descriptions.push((slot * 2, desc));
        }
        for &(_, slot) in &sampler_bindings {
            let desc = ArgumentDescriptor::new().map_err(err)?;
            desc.set_index((slot * 2 + 1) as usize).map_err(err)?;
            desc.set_data_type(DataType::DataTypeSampler).map_err(err)?;
            descriptions.push((slot * 2 + 1, desc));
        }
        descriptions.sort_unstable_by_key(|(index, _)| *index);
        let descriptions: Vec<_> = descriptions.into_iter().map(|(_, desc)| desc).collect();
        let encoder = metal.new_argument_encoder(&descriptions).map_err(err)?;
        let buffer = metal
            .new_buffer(
                encoder.encoded_length().map_err(err)?,
                ResourceOptions::SHARED,
            )
            .map_err(err)?;
        encoder.set_argument_buffer(&buffer, 0).map_err(err)?;
        for &(index, slot) in &texture_bindings {
            if let R::Texture { texture, .. } = &resources[index] {
                encoder
                    .set_texture(Some(texture), (slot * 2) as usize)
                    .map_err(err)?;
            }
        }
        for &(index, slot) in &sampler_bindings {
            if let R::Sampler { sampler, .. } = &resources[index] {
                encoder
                    .set_sampler_state(Some(sampler), (slot * 2 + 1) as usize)
                    .map_err(err)?;
            }
        }
        Some(buffer)
    } else {
        None
    };
    let max_buffer = buffer_bindings
        .iter()
        .map(|(_, slot, _)| *slot)
        .chain(vertex_slots.iter().map(|(slot, _, _)| *slot))
        .chain(sizes.as_ref().and(sizes_info.as_ref().map(|v| v.0)))
        .chain(fragment_resources.as_ref().and(packed_slot))
        .max();
    let mut descriptor = ArgumentTableDescriptor::new();
    if let Some(slot) = max_buffer {
        descriptor
            .set_max_buffer_bind_count(slot as usize + 1)
            .map_err(err)?;
    }
    if let Some(slot) = texture_bindings
        .iter()
        .filter(|_| packed_slot.is_none())
        .map(|(_, slot)| *slot)
        .max()
    {
        descriptor
            .set_max_texture_bind_count(slot as usize + 1)
            .map_err(err)?;
    }
    if let Some(slot) = sampler_bindings
        .iter()
        .filter(|_| packed_slot.is_none())
        .map(|(_, slot)| *slot)
        .max()
    {
        descriptor
            .set_max_sampler_state_bind_count(slot as usize + 1)
            .map_err(err)?;
    }
    let table = metal.new_mtl4_argument_table(&descriptor).map_err(err)?;
    for (index, slot, _) in buffer_bindings {
        if let R::Buffer { buffer, offset, .. } = &resources[index] {
            table
                .set_buffer(
                    buffer,
                    usize::try_from(*offset).map_err(|_| "buffer offset overflow")?,
                    slot as usize,
                )
                .map_err(err)?;
        }
    }
    for (index, slot) in texture_bindings
        .into_iter()
        .filter(|_| packed_slot.is_none())
    {
        if let R::Texture { texture, .. } = &resources[index] {
            table.set_texture(texture, slot as usize).map_err(err)?;
        }
    }
    for (index, slot) in sampler_bindings
        .into_iter()
        .filter(|_| packed_slot.is_none())
    {
        if let R::Sampler { sampler, .. } = &resources[index] {
            table
                .set_sampler_state(sampler, slot as usize)
                .map_err(err)?;
        }
    }
    for ((slot, offset, _), buffer) in vertex_slots.iter().zip(&vertices) {
        table
            .set_buffer(
                buffer,
                usize::try_from(*offset).map_err(|_| "vertex offset overflow")?,
                *slot as usize,
            )
            .map_err(err)?;
    }
    if let (Some(buffer), Some((slot, _, _))) = (&sizes, sizes_info) {
        table.set_buffer(buffer, 0, slot as usize).map_err(err)?;
    }
    if let (Some(buffer), Some(slot)) = (&fragment_resources, packed_slot) {
        table.set_buffer(buffer, 0, slot as usize).map_err(err)?;
    }
    Ok(RenderBindings {
        table,
        resources,
        vertices,
        sizes,
        fragment_resources,
    })
}

/// Submits the wgpu producer commands, then executes the Metal 4 stages.
///
/// # Safety
///
/// The caller must ensure that all objects belong to `device`, every buffer
/// has been initialized through wgpu, the shader bindings and dispatch sizes
/// are valid, and no other CPU or GPU work conflicts with these buffers until
/// the event-gated consumer completes. Subsequent accesses must be submitted
/// on `queue` after this call; CPU accesses require explicit completion.
/// All producers must be included in `producer` or already submitted to `queue`.
pub unsafe fn execute_after_wgpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    producer: wgpu::CommandBuffer,
    buffers: &[&wgpu::Buffer],
    stages: &[Stage<'_>],
) -> Result<(), String> {
    let timing = std::env::var_os("SUNRISE_METAL4_TIMING")
        .is_some()
        .then(std::time::Instant::now);
    if !queue.belongs_to_device(device) {
        return Err("wgpu queue belongs to a different logical device".into());
    }
    crate::native_pending::enable(queue)?;
    let submission = queue.submit([producer]);
    // Use wgpu's own fence and exact submission value: unlike queue-wide
    // staged events, these cannot be consumed by a concurrent submission.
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
            .map_err(|error| format!("wgpu producer did not complete: {error:?}"))?;
        None
    };
    let producer_done = timing.map(|_| std::time::Instant::now());
    // SAFETY: the producer has completed or the native queue will wait on its
    // exact fence value; the caller upholds the remaining resource guarantees.
    let result = unsafe {
        execute_with_wait(
            device,
            buffers,
            stages,
            event_wait.as_ref().map(|(event, value)| (event, *value)),
            Some(queue),
        )
    };
    if let (Some(start), Some(producer_done)) = (timing, producer_done) {
        static SAMPLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAMPLES
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .is_multiple_of(240)
        {
            eprintln!(
                "Metal 4 culling timing: producer_handoff={:.3}ms execute_and_wait={:.3}ms",
                (producer_done - start).as_secs_f64() * 1000.0,
                producer_done.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
    result
}

/// Executes the stages in order and waits until Metal 4 has finished.
///
/// # Safety
///
/// Every pipeline and buffer must belong to `device` and remain valid until this
/// call completes. Buffer order and lengths must satisfy the shader layouts.
/// All prior GPU accesses must finish before this call; no other GPU or CPU
/// access may conflict until it returns. The caller must preserve wgpu resource
/// initialization and state-tracking requirements across this external work.
pub unsafe fn execute(
    device: &wgpu::Device,
    buffers: &[&wgpu::Buffer],
    stages: &[Stage<'_>],
) -> Result<(), String> {
    // SAFETY: the public caller supplies the ordering and resource guarantees.
    unsafe { execute_with_wait(device, buffers, stages, None, None) }
}

unsafe fn execute_with_wait(
    device: &wgpu::Device,
    buffers: &[&wgpu::Buffer],
    stages: &[Stage<'_>],
    producer_event: Option<(&metal_rust::metal::Event, u64)>,
    consumer: Option<&wgpu::Queue>,
) -> Result<(), String> {
    fn err(e: impl std::fmt::Debug) -> String {
        format!("{e:?}")
    }
    if buffers
        .iter()
        .any(|buffer| !buffer.belongs_to_device(device))
    {
        return Err("buffer belongs to a different logical device".into());
    }
    if stages
        .iter()
        .any(|stage| !stage.pipeline.belongs_to_device(device))
    {
        return Err("compute pipeline belongs to a different logical device".into());
    }
    // SAFETY: the caller ensures every resource belongs to this live device.
    let hal_device =
        unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.ok_or("Metal device unavailable")?;
    let metal = hal_device.metal_rust_facade_device();
    let mut native_buffers = Vec::with_capacity(buffers.len());
    for buffer in buffers {
        // SAFETY: the caller keeps the resource live and orders its GPU accesses.
        let hal = unsafe { buffer.as_hal::<wgpu::hal::api::Metal>() }
            .ok_or("Metal buffer unavailable")?;
        if !hal_device.interop_owns_buffer(&hal) {
            return Err("buffer belongs to a different Metal device".into());
        }
        native_buffers.push(unsafe { hal_device.metal_rust_buffer(&hal) }.map_err(err)?);
    }
    let residency = metal
        .new_residency_set(&ResidencySetDescriptor::new().map_err(err)?)
        .map_err(err)?;
    for buffer in &native_buffers {
        residency
            .add_allocations(&[ResidencyAllocation::Buffer(buffer)])
            .map_err(err)?;
    }
    let mut native_stages = Vec::with_capacity(stages.len());
    for stage in stages {
        // SAFETY: the caller ensures the pipeline belongs to this device.
        let hal = unsafe { stage.pipeline.as_hal::<wgpu::hal::api::Metal>() }
            .ok_or("Metal pipeline unavailable")?;
        if !hal_device.interop_owns_compute_pipeline(&hal) {
            return Err("compute pipeline belongs to a different Metal device".into());
        }
        let pipeline = unsafe { hal_device.metal_rust_compute_pipeline(&hal) };
        let (size_slot, sized_bindings) = hal
            .interop_buffer_sizes()
            .ok_or("missing size-table slot")?;
        let mut size_bytes = Vec::with_capacity(sized_bindings.len() * 4);
        for (group, binding, element) in sized_bindings {
            if group != 0 || element != 0 {
                return Err("unsupported buffer binding array".into());
            }
            let buffer = buffers
                .get(binding as usize)
                .ok_or("missing buffer for size table")?;
            size_bytes.extend_from_slice(
                &u32::try_from(buffer.size())
                    .unwrap_or(u32::MAX)
                    .to_ne_bytes(),
            );
        }
        // Metal-Rust requires nonempty buffers even when the shader uses no runtime arrays.
        if size_bytes.is_empty() {
            size_bytes.extend_from_slice(&0_u32.to_ne_bytes());
        }
        let sizes = metal
            .new_buffer(size_bytes.len(), ResourceOptions::SHARED)
            .map_err(err)?;
        sizes.write(0, &size_bytes).map_err(err)?;
        residency
            .add_allocations(&[ResidencyAllocation::Buffer(&sizes)])
            .map_err(err)?;
        let mut slots = Vec::with_capacity(native_buffers.len());
        let mut max_slot = size_slot;
        for index in 0..native_buffers.len() {
            let slot = hal
                .interop_buffer_slot(0, index as u32)
                .ok_or("missing buffer binding")?;
            max_slot = max_slot.max(slot);
            slots.push(slot);
        }
        let mut descriptor = ArgumentTableDescriptor::new();
        descriptor
            .set_max_buffer_bind_count(max_slot as usize + 1)
            .map_err(err)?;
        let table = metal.new_mtl4_argument_table(&descriptor).map_err(err)?;
        for (buffer, slot) in native_buffers.iter().zip(slots) {
            table.set_buffer(buffer, 0, slot as usize).map_err(err)?;
        }
        table
            .set_buffer(&sizes, 0, size_slot as usize)
            .map_err(err)?;
        native_stages.push((
            pipeline,
            table,
            sizes,
            hal.interop_workgroup_size(),
            hal.interop_threadgroup_memory_sizes().to_vec(),
            stage.groups,
        ));
    }
    // Release HAL guards before any future wgpu submission can take its resource lock.
    drop(hal_device);
    residency.commit().map_err(err)?;
    let queue = metal.new_mtl4_command_queue().map_err(err)?;
    queue.add_residency_set(&residency).map_err(err)?;
    if let Some((event, value)) = producer_event {
        queue.wait_for_event(event, value).map_err(err)?;
    }
    let allocator = metal.new_mtl4_command_allocator().map_err(err)?;
    let fence = metal.new_fence().map_err(err)?;
    let mut command = metal
        .new_mtl4_command_buffer()
        .map_err(err)?
        .begin(&allocator, None)
        .map_err(err)?;
    let mut previous_stage = false;
    for (pipeline, table, _sizes, threads, memory, groups) in &native_stages {
        if groups.contains(&0) {
            continue;
        }
        let encoder = command.compute_encoder().map_err(err)?;
        if previous_stage {
            encoder
                .wait_for_fence(&fence, Stages::StageDispatch)
                .map_err(err)?;
        }
        encoder.set_compute_pipeline_state(pipeline).map_err(err)?;
        for (slot, &length) in memory.iter().enumerate() {
            encoder
                .set_threadgroup_memory_length(length.next_multiple_of(16) as usize, slot)
                .map_err(err)?;
        }
        encoder.set_argument_table(Some(table)).map_err(err)?;
        encoder
            .dispatch_threadgroups(
                Size::new(groups[0] as usize, groups[1] as usize, groups[2] as usize),
                Size::new(threads[0], threads[1], threads[2]),
            )
            .map_err(err)?;
        encoder
            .update_fence(&fence, Stages::StageDispatch)
            .map_err(err)?;
        encoder.end().map_err(err)?;
        previous_stage = true;
    }
    let completion = metal.new_shared_event().map_err(err)?;
    let submitted = queue
        .submit(vec![command.end().map_err(err)?], None)
        .map_err(err)?;
    if let Some(consumer) = consumer {
        crate::native_pending::retain(
            submitted,
            (
                queue.clone(),
                allocator,
                residency,
                fence,
                native_stages,
                native_buffers,
                buffers.iter().map(|b| (*b).clone()).collect::<Vec<_>>(),
                stages
                    .iter()
                    .map(|s| s.pipeline.clone())
                    .collect::<Vec<_>>(),
            ),
        );
        queue.signal_event(&completion.as_event(), 1).map_err(err)?;
        crate::native_pending::gate(device, consumer, completion)?;
    } else {
        submitted.wait().map_err(err)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal4_is_selected_only_for_requested_metal_backend() {
        assert!(enabled_setting(None));
        assert!(enabled_setting(Some(std::ffi::OsStr::new("1"))));
        assert!(!enabled_setting(Some(std::ffi::OsStr::new("0"))));
        for backend in [
            wgpu::Backend::Vulkan,
            wgpu::Backend::Dx12,
            wgpu::Backend::Gl,
            wgpu::Backend::BrowserWebGpu,
            wgpu::Backend::Noop,
        ] {
            assert!(!backend_is_eligible(true, backend), "{backend:?}");
        }
        assert!(!backend_is_eligible(false, wgpu::Backend::Metal));
        assert!(backend_is_eligible(true, wgpu::Backend::Metal));
    }

    #[test]
    #[ignore]
    fn wgpu_signal_releases_metal4_queue_without_cpu_producer_wait() {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        // SAFETY: these guards only retain the device and stage an event on
        // this test's private queue; no other thread submits to it.
        let hal_device = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        let metal = hal_device.metal_rust_facade_device();
        let producer_event = metal.new_shared_event().unwrap();
        let completed_event = metal.new_shared_event().unwrap();
        let native_queue = metal.new_mtl4_command_queue().unwrap();
        let source = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wgpu to Metal 4 event test source"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let native_source = {
            // SAFETY: the wgpu buffer and device remain live until both queues finish.
            let buffer = unsafe { source.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            unsafe { hal_device.metal_rust_buffer(&buffer) }.unwrap()
        };
        let readback = metal.new_buffer(4, ResourceOptions::SHARED).unwrap();
        let residency = metal
            .new_residency_set(&ResidencySetDescriptor::new().unwrap())
            .unwrap();
        residency
            .add_allocations(&[
                ResidencyAllocation::Buffer(&native_source),
                ResidencyAllocation::Buffer(&readback),
            ])
            .unwrap();
        residency.commit().unwrap();
        native_queue.add_residency_set(&residency).unwrap();
        let allocator = metal.new_mtl4_command_allocator().unwrap();
        let mut command = metal
            .new_mtl4_command_buffer()
            .unwrap()
            .begin(&allocator, None)
            .unwrap();
        let copy = command.compute_encoder().unwrap();
        copy.copy_buffer(&native_source, 0..4, &readback, 0)
            .unwrap();
        copy.end().unwrap();
        let command = command.end().unwrap();
        let hal_queue = unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        // SAFETY: the retained shared event belongs to the same Metal device
        // and stays alive through both queues' completion.
        unsafe { hal_queue.add_signal_metal_rust_event(&producer_event, 1) };
        drop(hal_queue);
        drop(hal_device);
        queue.write_buffer(&source, 0, &0x1234_5678_u32.to_ne_bytes());
        queue.submit([]);
        native_queue
            .wait_for_event(&producer_event.as_event(), 1)
            .unwrap();
        let submission = native_queue.submit(vec![command], None).unwrap();
        native_queue
            .signal_event(&completed_event.as_event(), 1)
            .unwrap();
        assert!(
            completed_event
                .wait_until_signaled_value(1, std::time::Duration::from_secs(5))
                .unwrap(),
            "Metal 4 queue did not observe the wgpu signal"
        );
        submission.wait().unwrap();
        assert_eq!(readback.read(0, 4).unwrap(), 0x1234_5678_u32.to_ne_bytes());

        // Exercise the reverse handoff: Metal 4 signals an event that gates a
        // subsequently encoded wgpu copy on the same native device.
        let hal_queue = unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        hal_queue.enable_strict_event_sync().unwrap();
        // SAFETY: this private queue has no concurrent submitters and the event
        // belongs to its device; strict synchronization was enabled first.
        unsafe { hal_queue.add_wait_metal_rust_event(&completed_event, 2) };
        drop(hal_queue);
        let target = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal 4 to wgpu event readback"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&source, 0, &target, 0, 4);
        let index = queue.submit([encoder.finish()]);
        native_queue
            .signal_event(&completed_event.as_event(), 2)
            .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        target
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
            .unwrap();
        rx.recv().unwrap().unwrap();
        assert_eq!(
            &*target.slice(..).get_mapped_range().unwrap(),
            &0x1234_5678_u32.to_ne_bytes()
        );
        target.unmap();

        // The consumer is encoded before an unrelated queue submission. Its
        // own gate must still wait for the later Metal 4 producer.
        readback.write(0, &0xa1b2_c3d4_u32.to_ne_bytes()).unwrap();
        let allocator = metal.new_mtl4_command_allocator().unwrap();
        let mut native = metal
            .new_mtl4_command_buffer()
            .unwrap()
            .begin(&allocator, None)
            .unwrap();
        let copy = native.compute_encoder().unwrap();
        copy.copy_buffer(&readback, 0..4, &native_source, 0)
            .unwrap();
        copy.end().unwrap();
        let native = native.end().unwrap();
        let mut consumer = device.create_command_encoder(&Default::default());
        consumer.copy_buffer_to_buffer(&source, 0, &target, 0, 4);
        let consumer = consumer.finish();
        queue.submit([]);
        // SAFETY: the event and both queues use this test's device. The core
        // submission lock makes event staging specific to this submission.
        let (index, success) = unsafe {
            queue.submit_with_hal_prepare(
                [consumer],
                |raw| {
                    raw.as_any()
                        .downcast_ref::<wgpu::hal::metal::Queue>()
                        .unwrap()
                        .add_wait_metal_rust_event(&completed_event, 3)
                },
                |raw| {
                    raw.as_any()
                        .downcast_ref::<wgpu::hal::metal::Queue>()
                        .unwrap()
                        .remove_wait_metal_rust_event(&completed_event);
                },
            )
        };
        assert!(success);
        let finished = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let notified = finished.clone();
        queue.on_submitted_work_done(move || {
            notified.store(true, std::sync::atomic::Ordering::Release)
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
        while std::time::Instant::now() < deadline {
            device.poll(wgpu::PollType::Poll).unwrap();
            std::thread::yield_now();
        }
        let completed_before_signal = finished.load(std::sync::atomic::Ordering::Acquire);
        let native_submission = native_queue.submit(vec![native], None).unwrap();
        native_queue
            .signal_event(&completed_event.as_event(), 3)
            .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        target
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
            .unwrap();
        rx.recv().unwrap().unwrap();
        assert_eq!(
            &*target.slice(..).get_mapped_range().unwrap(),
            &0xa1b2_c3d4_u32.to_ne_bytes()
        );
        target.unmap();
        native_submission.wait().unwrap();
        assert!(
            !completed_before_signal,
            "consumer completed before the Metal 4 signal"
        );
    }

    #[test]
    #[ignore]
    fn exact_submission_fence_survives_concurrent_wgpu_submissions() {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let input = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("concurrent fence input"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("concurrent fence output"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read> input: array<u32>; @group(0) @binding(1) var<storage, read_write> output: array<u32>; @compute @workgroup_size(1) fn main() { output[0] = input[0] + 1u; }".into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let other_queue = queue.clone();
            let other_device = device.clone();
            let start_ref = &start;
            let worker = scope.spawn(move || {
                start_ref.wait();
                for _ in 0..256 {
                    let encoder = other_device.create_command_encoder(&Default::default());
                    other_queue.submit([encoder.finish()]);
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            });
            start.wait();
            for value in 0..16_u32 {
                queue.write_buffer(&input, 0, &value.to_ne_bytes());
                let mut encoder = device.create_command_encoder(&Default::default());
                encoder.clear_buffer(&output, 0, None);
                // SAFETY: only this thread touches these two buffers; the
                // other thread submits commands with no resource accesses.
                unsafe {
                    execute_after_wgpu(
                        &device,
                        &queue,
                        encoder.finish(),
                        &[&input, &output],
                        &[Stage {
                            pipeline: &pipeline,
                            groups: [1, 1, 1],
                        }],
                    )
                }
                .unwrap();
                let (tx, rx) = std::sync::mpsc::channel();
                wgpu::util::DownloadBuffer::read_buffer(
                    &device,
                    &queue,
                    &output.slice(..),
                    move |r| {
                        tx.send(r.unwrap().to_vec()).unwrap();
                    },
                );
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                assert_eq!(
                    rx.recv().unwrap(),
                    (value + 1).to_ne_bytes(),
                    "iteration {value}"
                );
            }
            worker.join().unwrap();
        });
    }

    #[test]
    #[ignore]
    fn imported_wgpu_buffers_and_pipeline_execute_on_metal4() {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        assert!(
            is_available(&device),
            "Metal 4 executor must be available on this device"
        );
        let (other_device, other_queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        assert!(queue.belongs_to_device(&device));
        assert!(!other_queue.belongs_to_device(&device));
        assert!(other_queue.belongs_to_device(&other_device));
        let input = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&input, 0, &41_u32.to_ne_bytes());
        let mut initialize = device.create_command_encoder(&Default::default());
        initialize.clear_buffer(&output, 0, None);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage, read> input: array<u32>; @group(0) @binding(1) var<storage, read_write> output: array<u32>; @compute @workgroup_size(1) fn main() { output[0] = input[0] + 1u; }".into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        assert!(input.belongs_to_device(&device));
        assert!(!input.belongs_to_device(&other_device));
        assert!(pipeline.belongs_to_device(&device));
        assert!(!pipeline.belongs_to_device(&other_device));
        // SAFETY: all objects were created by this device; its upload completed,
        // and there is no concurrent CPU or GPU use until execute returns.
        unsafe {
            execute_after_wgpu(
                &device,
                &queue,
                initialize.finish(),
                &[&input, &output],
                &[Stage {
                    pipeline: &pipeline,
                    groups: [1, 1, 1],
                }],
            )
        }
        .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        wgpu::util::DownloadBuffer::read_buffer(&device, &queue, &output.slice(..), move |r| {
            tx.send(r.unwrap().to_vec()).unwrap()
        });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(rx.recv().unwrap(), 42_u32.to_ne_bytes());
    }
    #[test]
    #[ignore]
    fn executes_real_terrain_culling_with_wgpu_buffers() {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let lengths = [256_u64, 160, 20, 192, 64, 80, 32, 88, 4];
        let buffers: Vec<_> = lengths
            .into_iter()
            .enumerate()
            .map(|(i, size)| {
                let usage = wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC
                    | if i == 0 {
                        wgpu::BufferUsages::UNIFORM
                    } else {
                        wgpu::BufferUsages::STORAGE
                    };
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            })
            .collect();
        for (buffer, size) in buffers.iter().zip(lengths) {
            queue.write_buffer(buffer, 0, &vec![0; size as usize]);
        }
        for (offset, value) in [
            (0, 2_u32),
            (4, 2),
            (8, 1),
            (12, 3),
            (20, 2),
            (48, 1),
            (52, 1),
            (56, 1),
        ] {
            queue.write_buffer(&buffers[0], offset, &value.to_ne_bytes());
        }
        queue.write_buffer(&buffers[2], 16, &4_u32.to_ne_bytes());
        queue.write_buffer(&buffers[3], 32, &4_u32.to_ne_bytes());
        queue.write_buffer(&buffers[3], 36, &1_u32.to_ne_bytes());
        queue.write_buffer(&buffers[3], 40, &0x8000_0000_u32.to_ne_bytes());
        // A second record lies outside the render distance and must not emit a draw.
        queue.write_buffer(&buffers[3], 96, &1_u32.to_ne_bytes());
        queue.write_buffer(&buffers[3], 112, &10_u32.to_ne_bytes());
        queue.write_buffer(&buffers[3], 132, &1_u32.to_ne_bytes());
        queue.write_buffer(&buffers[3], 136, &0x8000_0000_u32.to_ne_bytes());
        queue.submit([]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let entries: Vec<_> = (0..9)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: matches!(binding, 2 | 3 | 8),
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../sunrise-client-render/src/gfx/gpu_culling.wgsl").into(),
            ),
        });
        let pipelines: Vec<_> = ["apply", "cull", "scan", "scatter", "pad_draws"]
            .into_iter()
            .map(|name| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&layout),
                    module: &shader,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        let stages: Vec<_> = pipelines
            .iter()
            .map(|pipeline| Stage {
                pipeline,
                groups: [1, 1, 1],
            })
            .collect();
        let refs: Vec<_> = buffers.iter().collect();
        // SAFETY: all resources belong to this device, uploads completed, and no conflicting work runs until return.
        unsafe { execute(&device, &refs, &stages) }.unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        wgpu::util::DownloadBuffer::read_buffer(&device, &queue, &buffers[5].slice(..), move |r| {
            tx.send(r.unwrap().to_vec()).unwrap()
        });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let result = rx.recv().unwrap();
        let expected: Vec<u8> = [6_u32, 1, 0, 4, 0]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect();
        assert_eq!(&result[..20], expected);
        assert_eq!(&result[20..], &[0; 60]);
        // Keep the previous frame's draw buffer intact; only reset the per-frame
        // counters and move the distance outside the accepted range.
        queue.write_buffer(&buffers[0], 20, &0_u32.to_ne_bytes());
        queue.write_buffer(&buffers[4], 0, &[0; 64]);
        queue.submit([]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        // SAFETY: the prior Metal and wgpu work completed and all resources remain live.
        unsafe { execute(&device, &refs, &stages) }.unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        wgpu::util::DownloadBuffer::read_buffer(&device, &queue, &buffers[5].slice(..), move |r| {
            tx.send(r.unwrap().to_vec()).unwrap()
        });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(
            rx.recv().unwrap(),
            [0; 80],
            "a rejected section must clear stale draws"
        );
    }
}
