#[cfg(feature = "trace")]
use alloc::string::ToString as _;
use alloc::{boxed::Box, string::String, sync::Arc, vec, vec::Vec};
use core::{
    mem::{self, ManuallyDrop},
    num::NonZeroU64,
    ptr::NonNull,
    sync::atomic::Ordering,
};
use smallvec::SmallVec;
use thiserror::Error;
use wgt::{
    error::{ErrorType, WebGpuError},
    AccelerationStructureFlags,
};

use super::{life::LifetimeTracker, Device};
#[cfg(feature = "trace")]
use crate::device::trace::{Action, IntoTrace};
use crate::{
    api_log,
    command::{
        validate_linear_texture_data, validate_texture_buffer_copy,
        validate_texture_copy_dst_format, validate_texture_copy_range, ClearError,
        CommandAllocator, CommandBuffer, CommandEncoder, CommandEncoderError, CopyRange, CopySide,
        TransferError,
    },
    device::{DeviceError, QueueDescriptor, WaitIdleError},
    get_lowest_common_denom, hal_label,
    init_tracker::{has_copy_partial_init_tracker_coverage, TextureInitRange},
    lock::{rank, Mutex, MutexGuard, RwLock, RwLockWriteGuard},
    ray_tracing::{BlasCompactReadyPendingClosure, CompactBlasError},
    ray_tracing_pipeline,
    resource::{
        Blas, BlasCompactState, BlasDescriptor, BlasState, Buffer, BufferAccessError,
        BufferMapState, DestroyedBuffer, DestroyedQuerySet, DestroyedResourceError,
        DestroyedTexture, FlushedStagingBuffer, InvalidOrDestroyedResourceError,
        InvalidResourceError, Labeled, ParentDevice, ResourceErrorIdent, ResourceState,
        StagingBuffer, Texture, TextureInner, Trackable, TrackingData,
    },
    resource_log,
    scratch::ScratchBuffer,
    snatch::{SnatchGuard, Snatchable},
    track::{self, Tracker, TrackerIndex},
    FastHashMap, LabelHelpers, SubmissionIndex,
};
use crate::{device::resource::CommandIndices, resource::RawResourceAccess};

pub struct Queue {
    raw: Box<dyn hal::DynQueue>,
    pub(crate) pending_writes: Mutex<PendingWrites>,
    life_tracker: Mutex<LifetimeTracker>,
    label: String,
    // The device needs to be dropped last (`Device.zero_buffer` might be referenced by the encoder in pending writes).
    pub(crate) device: Arc<Device>,
}

impl Queue {
    pub(crate) fn new(
        device: Arc<Device>,
        raw: Box<dyn hal::DynQueue>,
        desc: QueueDescriptor,
        instance_flags: wgt::InstanceFlags,
    ) -> Result<Self, DeviceError> {
        let pending_encoder = device
            .command_allocator
            .acquire_encoder(device.raw(), raw.as_ref())
            .map_err(DeviceError::from_hal);

        let pending_encoder = match pending_encoder {
            Ok(pending_encoder) => pending_encoder,
            Err(e) => {
                return Err(e);
            }
        };

        let mut pending_writes = PendingWrites::new(pending_encoder, instance_flags);

        let zero_buffer = device.zero_buffer.as_ref();
        pending_writes.activate();
        unsafe {
            pending_writes
                .command_encoder
                .transition_buffers(&[hal::BufferBarrier {
                    buffer: zero_buffer,
                    usage: hal::StateTransition {
                        from: wgt::BufferUses::empty(),
                        to: wgt::BufferUses::COPY_DST,
                    },
                }]);
            pending_writes
                .command_encoder
                .clear_buffer(zero_buffer, 0..super::ZERO_BUFFER_SIZE);
            pending_writes
                .command_encoder
                .transition_buffers(&[hal::BufferBarrier {
                    buffer: zero_buffer,
                    usage: hal::StateTransition {
                        from: wgt::BufferUses::COPY_DST,
                        to: wgt::BufferUses::COPY_SRC,
                    },
                }]);
        }

        Ok(Queue {
            raw,
            device,
            label: desc.label.to_string(),
            pending_writes: Mutex::new(rank::QUEUE_PENDING_WRITES, pending_writes),
            life_tracker: Mutex::new(rank::QUEUE_LIFE_TRACKER, LifetimeTracker::new()),
        })
    }

    pub(crate) fn raw(&self) -> &dyn hal::DynQueue {
        self.raw.as_ref()
    }

    #[track_caller]
    pub(crate) fn lock_life<'a>(&'a self) -> MutexGuard<'a, LifetimeTracker> {
        self.life_tracker.lock()
    }

    /// Ensure the surface texture is in the PRESENT state, clearing it if it was never rendered to.
    /// Submits any necessary work to the GPU before the HAL present call.
    ///
    /// See <https://github.com/gfx-rs/wgpu/issues/6748>
    pub(crate) fn prepare_surface_texture_for_present(
        &self,
        texture: &Arc<Texture>,
    ) -> Result<(), DeviceError> {
        let snatch_guard = self.device.snatchable_lock.read();
        let submission = self.allocate_submission(snatch_guard)?;
        let device = &self.device;

        // If the texture is uninitialized it needs to be cleared before presenting
        let needs_clear = {
            let status = texture.initialization_status.read();
            status
                .mips
                .first()
                .is_some_and(|mip| mip.check(0..1).is_some())
        };

        let mut pending_writes = self.pending_writes.lock();

        if needs_clear {
            // After encoding the clear operation, we must not return without
            // adding the texture to `pending_writes`.
            let encoder = pending_writes.activate();
            let mut trackers = device.trackers.lock();
            crate::command::clear_texture(
                texture,
                TextureInitRange {
                    mip_range: 0..1,
                    layer_range: 0..1,
                },
                None,
                encoder,
                &mut trackers.textures,
                &device.alignments,
                device.zero_buffer.as_ref(),
                &submission.snatch_guard,
                device.instance_flags,
            )
            .map_err(|e| match e {
                ClearError::Device(e) => e,
                _ => DeviceError::Lost,
            })?;
            texture.initialization_status.write().mips[0].drain(0..1);
        }

        // Transition the texture to PRESENT in the device tracker.
        // If it's already in PRESENT, this produces no barriers and we can skip the submission.
        //
        // This has to be after any clear_texture call because clear_texture modifies the tracker state internally.
        // Computing transitions afterward ensures they reflect the actual current state.
        let pending = {
            let mut trackers = device.trackers.lock();
            let pending: Vec<track::PendingTransition<wgt::TextureUses>> = trackers
                .textures
                .set_single(
                    texture,
                    texture.full_range.clone(),
                    wgt::TextureUses::PRESENT,
                )
                .collect();
            pending
        };

        if pending.is_empty() {
            // This assert checks that we don't return here if we encoded a
            // clear operation for the texture, which would be a problem since
            // we haven't done anything yet to ensure it stays alive. If we
            // cleared the texture, then we must have produced a barrier to put
            // it in PRESENT state, so `pending` will not be empty.
            debug_assert!(!needs_clear);
            return Ok(());
        }

        // Emit the transition barriers to PRESENT.
        {
            let raw_texture = texture
                .raw(&submission.snatch_guard)
                .ok_or(DeviceError::Lost)?;
            let barriers: Vec<hal::TextureBarrier<'_, dyn hal::DynTexture>> = pending
                .into_iter()
                .map(|pt| pt.into_hal(raw_texture))
                .collect();

            let encoder = pending_writes.activate();
            // SAFETY:
            // - The encoder is in the recording state after `activate()`
            // - The texture is kept alive by adding it to `PendingWrites` below
            unsafe {
                encoder.transition_textures(&barriers);
            }
        }

        // Add the texture to `PendingWrites`. This will cause `submit()` to:
        // - Flush any pending writes to the texture.
        // - Include the texture in `surface_textures` for the submission.
        // - Keep the texture alive so the texture and its clear_view aren't
        //   destroyed before the GPU finishes the `clear_texture` operation
        //   encoded above.
        pending_writes.insert_texture(texture);

        submission.submit(pending_writes)?;

        Ok(())
    }

    /// Maintains the queue's list of finished command buffers.
    ///
    /// Command buffers submitted before `submission_index` was submitted
    /// stop being tracked and callbacks which are waiting for them are
    /// returned. Also returned is whether the queue is empty. This may
    /// be stale unless new submissions are prevented by locking
    /// [`Device::command_indices`]
    pub(crate) fn maintain(
        &self,
        submission_index: u64,
        snatch_guard: &SnatchGuard,
    ) -> (
        SmallVec<[SubmittedWorkDoneClosure; 1]>,
        Vec<super::BufferMapPendingClosure>,
        Vec<BlasCompactReadyPendingClosure>,
        bool,
    ) {
        let mut life_tracker = self.lock_life();
        let submission_closures = life_tracker.triage_submissions(submission_index);

        let mapping_closures = life_tracker.handle_mapping(snatch_guard);
        let blas_closures = life_tracker.handle_compact_read_back();

        let queue_empty = life_tracker.queue_empty();

        (
            submission_closures,
            mapping_closures,
            blas_closures,
            queue_empty,
        )
    }
}

crate::impl_resource_type!(Queue);
crate::impl_labeled!(Queue);
crate::impl_parent_device!(Queue);
crate::impl_storage_item!(Queue);

impl Drop for Queue {
    #[allow(trivial_casts)]
    fn drop(&mut self) {
        profiling::scope!("Queue::drop");
        api_log!("Queue::drop {:?}", self as *const _);
        resource_log!("Drop {}", self.error_ident());

        // On Vulkan, pending presents are not tracked by fences.
        // wait_for_idle covers both fence-tracked submissions and pending presents.
        let result = {
            // Synchronizes with surfaces being configured on other threads.
            let _command_indices = self.device.command_indices.write();
            unsafe { self.raw.wait_for_idle() }
        };
        match result {
            Ok(()) => {}
            Err(hal::DeviceError::Lost) => {
                self.device.handle_hal_error(hal::DeviceError::Lost);
            }
            Err(e) => {
                log::error!("Unexpected error while waiting for queue idle on drop: {e:?}");
                #[cfg(feature = "std")]
                std::process::abort();
                #[cfg(not(feature = "std"))]
                panic!("Unexpected error while waiting for queue idle on drop: {e:?}");
            }
        }

        let last_successful_submission_index = self
            .device
            .last_successful_submission_index
            .load(Ordering::Acquire);

        let snatch_guard = self.device.snatchable_lock.read();
        let (submission_closures, mapping_closures, blas_compact_ready_closures, queue_empty) =
            self.maintain(last_successful_submission_index, &snatch_guard);
        drop(snatch_guard);

        assert!(queue_empty);

        let closures = crate::device::UserClosures {
            mappings: mapping_closures,
            blas_compact_ready: blas_compact_ready_closures,
            submissions: submission_closures,
            device_lost_invocations: SmallVec::new(),
        };

        closures.fire();
    }
}

#[cfg(send_sync)]
pub type SubmittedWorkDoneClosure = Box<dyn FnOnce() + Send + 'static>;
#[cfg(not(send_sync))]
pub type SubmittedWorkDoneClosure = Box<dyn FnOnce() + 'static>;

/// A texture or buffer to be freed soon.
///
/// This is just a tagged raw texture or buffer, generally about to be added to
/// some other more specific container like:
///
/// - `PendingWrites::temp_resources`: resources used by queue writes and
///   unmaps, waiting to be folded in with the next queue submission
///
/// - `ActiveSubmission::temp_resources`: temporary resources used by a queue
///   submission, to be freed when it completes
#[derive(Debug)]
pub enum TempResource {
    StagingBuffer(FlushedStagingBuffer),
    ScratchBuffer(ScratchBuffer),
    DestroyedBuffer(DestroyedBuffer),
    DestroyedTexture(DestroyedTexture),
    DestroyedQuerySet(DestroyedQuerySet),
}

/// A series of raw [`CommandBuffer`]s that have been submitted to a
/// queue, and the [`wgpu_hal::CommandEncoder`] that built them.
///
/// [`CommandBuffer`]: hal::Api::CommandBuffer
/// [`wgpu_hal::CommandEncoder`]: hal::CommandEncoder
pub(crate) struct EncoderInFlight {
    inner: crate::command::InnerCommandEncoder,
    pub(crate) trackers: Tracker,
    pub(crate) temp_resources: Vec<TempResource>,
    /// We only need to keep these resources alive.
    _indirect_draw_validation_resources: crate::indirect_validation::DrawResources,

    /// These are the buffers that have been tracked by `PendingWrites`.
    pub(crate) pending_buffers: FastHashMap<TrackerIndex, Arc<Buffer>>,
    /// These are the textures that have been tracked by `PendingWrites`.
    pub(crate) pending_textures: FastHashMap<TrackerIndex, Arc<Texture>>,
    /// These are the BLASes that have been tracked by `PendingWrites`.
    pub(crate) pending_blas_s: FastHashMap<TrackerIndex, Arc<Blas>>,
    /// These are the shader binding data buffers that have been tracked by `PendingWrites`.
    /// Only need to keep these live while the writes wait.
    _pending_shader_binding_data: Vec<Arc<ray_tracing_pipeline::ShaderBindingData>>,
}

/// A private command encoder for writes made directly on the device
/// or queue.
///
/// Operations like `buffer_unmap`, `queue_write_buffer`, and
/// `queue_write_texture` need to copy data to the GPU. At the hal
/// level, this must be done by encoding and submitting commands, but
/// these operations are not associated with any specific wgpu command
/// buffer.
///
/// Instead, `Device::pending_writes` owns one of these values, which
/// has its own hal command encoder and resource lists. The commands
/// accumulated here are automatically submitted to the queue at the
/// sooner of:
///
/// 1. The user's next wgpu command buffer submission. (Pending writes
///    are inserted ahead of the user's commands.)
/// 2. The next `mapAsync` request for a buffer that has pending
///    writes.
///
/// Important:
/// When locking pending_writes be sure that tracker is not locked
/// and try to lock trackers for the minimum timespan possible
///
/// All uses of [`StagingBuffer`]s end up here.
#[derive(Debug)]
pub(crate) struct PendingWrites {
    // The command encoder needs to be destroyed before any other resource in pending writes.
    pub command_encoder: Box<dyn hal::DynCommandEncoder>,

    /// True if `command_encoder` is in the "recording" state, as
    /// described in the docs for the [`wgpu_hal::CommandEncoder`]
    /// trait.
    ///
    /// [`wgpu_hal::CommandEncoder`]: hal::CommandEncoder
    pub is_recording: bool,

    temp_resources: Vec<TempResource>,
    dst_buffers: FastHashMap<TrackerIndex, Arc<Buffer>>,
    dst_textures: FastHashMap<TrackerIndex, Arc<Texture>>,
    copied_blas_s: FastHashMap<TrackerIndex, Arc<Blas>>,
    /// Buffers of shader binding data that have been written to when creating their
    /// ray tracing pipelines.
    written_shader_binding_data: Vec<Arc<ray_tracing_pipeline::ShaderBindingData>>,
    instance_flags: wgt::InstanceFlags,

    /// Staging buffers that are the source of a copy recorded in
    /// `command_encoder`, and so need a `MAP_WRITE` -> `COPY_SRC` transition.
    ///
    /// See [`hoisted_buffer_barriers`] for why these are not recorded
    /// immediately. Moved to `temp_resources` in [`pre_submit`].
    ///
    /// [`hoisted_buffer_barriers`]: PendingWrites::hoisted_buffer_barriers
    /// [`pre_submit`]: PendingWrites::pre_submit
    hoisted_staging_buffers: Vec<FlushedStagingBuffer>,

    /// Buffer transitions that must happen before the copies recorded in
    /// `command_encoder`.
    ///
    /// Recording a barrier immediately before each copy means that a frame
    /// which calls `Queue::write_buffer` a few dozen times ends up with many
    /// back-to-back barrier/copy pairs, when a single barrier covering every
    /// buffer would have done just as well.
    ///
    /// Instead we accumulate the transitions here and record them all at once,
    /// into a command buffer that [`pre_submit`] places in front of
    /// `command_encoder`'s.
    ///
    /// Only a buffer's *first* transition in a batch may be hoisted like this.
    /// A buffer written more than once per batch gets a second, `COPY_DST` ->
    /// `COPY_DST` transition from the tracker (unless the adapter reports
    /// `COPY_DST` as an ordered usage), and that barrier exists precisely to
    /// separate the two copies, so it has to stay where it was recorded. See
    /// [`hoist_buffer_barrier`].
    ///
    /// [`pre_submit`]: PendingWrites::pre_submit
    /// [`hoist_buffer_barrier`]: PendingWrites::hoist_buffer_barrier
    hoisted_buffer_barriers: Vec<(Arc<Buffer>, hal::StateTransition<wgt::BufferUses>)>,
}

impl PendingWrites {
    pub fn new(
        command_encoder: Box<dyn hal::DynCommandEncoder>,
        instance_flags: wgt::InstanceFlags,
    ) -> Self {
        Self {
            command_encoder,
            is_recording: false,
            temp_resources: Vec::new(),
            dst_buffers: FastHashMap::default(),
            dst_textures: FastHashMap::default(),
            copied_blas_s: FastHashMap::default(),
            instance_flags,
            hoisted_staging_buffers: Vec::new(),
            hoisted_buffer_barriers: Vec::new(),
            written_shader_binding_data: Vec::new(),
        }
    }

    pub fn insert_buffer(&mut self, buffer: &Arc<Buffer>) {
        self.dst_buffers
            .insert(buffer.tracker_index(), buffer.clone());
    }

    pub fn insert_texture(&mut self, texture: &Arc<Texture>) {
        self.dst_textures
            .insert(texture.tracker_index(), texture.clone());
    }

    pub fn insert_blas(&mut self, blas: &Arc<Blas>) {
        self.copied_blas_s
            .insert(blas.tracker_index(), blas.clone());
    }

    pub fn use_shader_binding_data(&mut self, sbd: &Arc<ray_tracing_pipeline::ShaderBindingData>) {
        self.written_shader_binding_data.push(sbd.clone())
    }

    pub fn contains_buffer(&self, buffer: &Arc<Buffer>) -> bool {
        self.dst_buffers.contains_key(&buffer.tracker_index())
    }

    pub fn contains_texture(&self, texture: &Arc<Texture>) -> bool {
        self.dst_textures.contains_key(&texture.tracker_index())
    }

    pub fn consume_temp(&mut self, resource: TempResource) {
        self.temp_resources.push(resource);
    }

    /// Take ownership of a staging buffer that is the source of a copy
    /// recorded into this batch.
    ///
    /// This also queues up the staging buffer's `MAP_WRITE` -> `COPY_SRC`
    /// transition, so callers must not record one themselves.
    pub fn consume(&mut self, buffer: FlushedStagingBuffer) {
        self.hoisted_staging_buffers.push(buffer);
    }

    /// Queue up a buffer transition to be recorded ahead of this batch's
    /// copies.
    ///
    /// Returns the transition instead if it cannot be hoisted, in which case
    /// the caller must record it immediately, before its own copy. This happens
    /// when this batch has already copied into `buffer`: the transition is then
    /// a `COPY_DST` -> `COPY_DST` write-after-write barrier separating the
    /// earlier copy from the caller's, as hoisting it to the front of the
    /// batch would leave the two copies unsynchronized.
    ///
    /// See [`hoisted_buffer_barriers`].
    ///
    /// [`hoisted_buffer_barriers`]: PendingWrites::hoisted_buffer_barriers
    #[must_use]
    fn hoist_buffer_barrier(
        &mut self,
        buffer: &Arc<Buffer>,
        transition: Option<track::PendingTransition<wgt::BufferUses>>,
    ) -> Option<track::PendingTransition<wgt::BufferUses>> {
        let transition = transition?;

        // `dst_buffers` is only populated once a copy has been recorded, so
        // true here means an earlier copy in this batch already wrote `buffer`.
        if self.dst_buffers.contains_key(&buffer.tracker_index()) {
            return Some(transition);
        }

        self.hoisted_buffer_barriers
            .push((buffer.clone(), transition.usage));
        None
    }

    pub fn clear_buffer(
        &mut self,
        device: &Arc<Device>,
        buffer: &Arc<Buffer>,
        range: core::ops::Range<wgt::BufferAddress>,
        snatch_guard: &SnatchGuard,
    ) -> Result<(), QueueWriteError> {
        let transition = {
            let mut trackers = device.trackers.lock();
            trackers
                .buffers
                .set_single(buffer, wgt::BufferUses::COPY_DST)
        };
        let inline_transition = self.hoist_buffer_barrier(buffer, transition);

        let dst_raw = buffer.try_raw(snatch_guard)?;

        let encoder = self.activate();
        unsafe {
            if let Some(transition) = inline_transition {
                encoder.transition_buffers(&[transition.into_hal(buffer, snatch_guard)]);
            }
            encoder.clear_buffer(dst_raw, range.clone());
        }

        self.insert_buffer(buffer);

        // Ensure the overwritten bytes are marked as initialized so
        // they don't need to be nulled prior to mapping or binding.
        buffer.initialization_status.write().drain(range);

        Ok(())
    }

    /// Record every transition this batch of writes needs as a single barrier,
    /// into a command buffer placed ahead of the one holding the batch's
    /// copies.
    ///
    /// Returns the staging buffers whose transitions were recorded. The caller
    /// is responsible for keeping them alive until the submission completes.
    fn record_hoisted_barriers(
        &mut self,
        encoder: &mut EncoderInFlight,
        snatch_guard: &SnatchGuard,
    ) -> Result<Vec<FlushedStagingBuffer>, DeviceError> {
        let staging_buffers = mem::take(&mut self.hoisted_staging_buffers);
        let buffer_barriers = mem::take(&mut self.hoisted_buffer_barriers);

        if encoder.inner.device.raw().has_no_op_transitions() {
            return Ok(staging_buffers);
        }

        let barriers = staging_buffers
            .iter()
            .map(|staging_buffer| hal::BufferBarrier {
                buffer: staging_buffer.raw(),
                usage: hal::StateTransition {
                    from: wgt::BufferUses::MAP_WRITE,
                    to: wgt::BufferUses::COPY_SRC,
                },
            })
            .chain(buffer_barriers.iter().filter_map(|(buffer, usage)| {
                // The buffer may have been destroyed since the copy was
                // recorded, in which case there is nothing to sync.
                Some(hal::BufferBarrier {
                    buffer: buffer.raw(snatch_guard)?,
                    usage: usage.clone(),
                })
            }))
            .collect::<Vec<_>>();

        if !barriers.is_empty() {
            encoder
                .inner
                .open_pass(Some("(wgpu internal) PendingWrites Transit"))?;
            unsafe { encoder.inner.raw.transition_buffers(&barriers) };
            encoder.inner.close_and_push_front()?;
        }

        Ok(staging_buffers)
    }

    fn pre_submit(
        &mut self,
        command_allocator: &CommandAllocator,
        device: &Arc<Device>,
        queue: &Queue,
        snatch_guard: &SnatchGuard,
    ) -> Result<Option<EncoderInFlight>, DeviceError> {
        if self.is_recording {
            let pending_buffers = mem::take(&mut self.dst_buffers);
            let pending_textures = mem::take(&mut self.dst_textures);
            let pending_blas_s = mem::take(&mut self.copied_blas_s);
            let pending_shader_binding_data = mem::take(&mut self.written_shader_binding_data);

            let cmd_buf = unsafe { self.command_encoder.end_encoding() }
                .map_err(|e| device.handle_hal_error(e))?;
            self.is_recording = false;

            let new_encoder = command_allocator
                .acquire_encoder(device.raw(), queue.raw())
                .map_err(|e| device.handle_hal_error(e))?;

            let mut encoder = EncoderInFlight {
                inner: crate::command::InnerCommandEncoder {
                    raw: ManuallyDrop::new(mem::replace(&mut self.command_encoder, new_encoder)),
                    list: vec![cmd_buf],
                    device: device.clone(),
                    is_open: false,
                    api: crate::command::EncodingApi::InternalUse,
                    label: "(wgpu internal) PendingWrites command encoder".into(),
                },
                trackers: Tracker::new(device.ordered_buffer_usages, device.ordered_texture_usages),
                temp_resources: mem::take(&mut self.temp_resources),
                _indirect_draw_validation_resources: crate::indirect_validation::DrawResources::new(
                    device.clone(),
                ),
                pending_buffers,
                pending_textures,
                pending_blas_s,
                _pending_shader_binding_data: pending_shader_binding_data,
            };

            let staging_buffers = self.record_hoisted_barriers(&mut encoder, snatch_guard)?;
            encoder
                .temp_resources
                .extend(staging_buffers.into_iter().map(TempResource::StagingBuffer));

            Ok(Some(encoder))
        } else {
            self.dst_buffers.clear();
            self.dst_textures.clear();
            self.copied_blas_s.clear();
            self.written_shader_binding_data.clear();
            Ok(None)
        }
    }

    pub fn activate(&mut self) -> &mut dyn hal::DynCommandEncoder {
        if !self.is_recording {
            unsafe {
                self.command_encoder
                    .begin_encoding(hal_label(
                        Some("(wgpu internal) PendingWrites"),
                        self.instance_flags,
                    ))
                    .unwrap();
            }
            self.is_recording = true;
        }
        self.command_encoder.as_mut()
    }
}

impl Drop for PendingWrites {
    fn drop(&mut self) {
        unsafe {
            if self.is_recording {
                self.command_encoder.discard_encoding();
            }
        }
    }
}

#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum QueueWriteError {
    #[error(transparent)]
    Queue(#[from] DeviceError),
    #[error(transparent)]
    Transfer(#[from] TransferError),
    #[error(transparent)]
    MemoryInitFailure(#[from] ClearError),
    #[error(transparent)]
    DestroyedResource(#[from] DestroyedResourceError),
    #[error(transparent)]
    InvalidResource(#[from] InvalidResourceError),
}

impl From<InvalidOrDestroyedResourceError> for QueueWriteError {
    fn from(e: InvalidOrDestroyedResourceError) -> Self {
        match e {
            InvalidOrDestroyedResourceError::InvalidResource(e) => Self::InvalidResource(e),
            InvalidOrDestroyedResourceError::DestroyedResource(e) => Self::DestroyedResource(e),
        }
    }
}

impl WebGpuError for QueueWriteError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::Queue(e) => e.webgpu_error_type(),
            Self::Transfer(e) => e.webgpu_error_type(),
            Self::MemoryInitFailure(e) => e.webgpu_error_type(),
            Self::DestroyedResource(e) => e.webgpu_error_type(),
            Self::InvalidResource(e) => e.webgpu_error_type(),
        }
    }
}

#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum QueueSubmitError {
    #[error(transparent)]
    Queue(#[from] DeviceError),
    #[error(transparent)]
    DestroyedResource(#[from] DestroyedResourceError),
    #[error("{0} is still mapped")]
    BufferStillMapped(ResourceErrorIdent),
    #[error(transparent)]
    InvalidResource(#[from] InvalidResourceError),
    #[error(transparent)]
    CommandEncoder(#[from] CommandEncoderError),
    #[error(transparent)]
    ValidateAsActionsError(#[from] crate::ray_tracing::ValidateAsActionsError),
}

impl From<InvalidOrDestroyedResourceError> for QueueSubmitError {
    fn from(e: InvalidOrDestroyedResourceError) -> Self {
        match e {
            InvalidOrDestroyedResourceError::InvalidResource(e) => Self::InvalidResource(e),
            InvalidOrDestroyedResourceError::DestroyedResource(e) => Self::DestroyedResource(e),
        }
    }
}

impl WebGpuError for QueueSubmitError {
    fn webgpu_error_type(&self) -> ErrorType {
        match self {
            Self::Queue(e) => e.webgpu_error_type(),
            Self::CommandEncoder(e) => e.webgpu_error_type(),
            Self::ValidateAsActionsError(e) => e.webgpu_error_type(),
            Self::InvalidResource(e) => e.webgpu_error_type(),
            Self::DestroyedResource(_) | Self::BufferStillMapped(_) => ErrorType::Validation,
        }
    }
}

/// A command submission in the process of being assembled.
///
/// Within `wgpu_core`, enqueuing commands for execution on the GPU is a
/// three-step process:
///
/// 1) Call [`Queue::allocate_submission`] to acquire the necessary locks,
///    assign a submission index, wrap them all up as a [`PendingSubmission`],
///    and return it.
///
/// 2) Add the command buffers to be submitted to [`executions`], and note any
///    surface textures they reference in [`surface_textures`]. Contribute to
///    [`Queue::pending_writes`] as necessary.
///
/// 3) Acquire the pending writes lock. This may be done at any point between
///    the return from [`Queue::allocate_submission`] and the call to
///    [`submit`]. Typically it should be done as late as is possible given
///    any necessary pending writes activity.
///
/// 4) Call the `PendingSubmission`'s [`submit`] method (which is a convenience
///    wrapper around [`Queue::submit_pending_submission`]). Pass the pending
///    writes mutex guard to [`submit`].
///
/// It is also acceptable to drop the `PendingSubmission` without submitting;
/// this frees its locks in the appropriate order. This may be necessary when
/// those locks are required to access the state that determines whether a
/// submission is needed at all.
///
/// This split allows the various places in `wgpu_core` that need to submit
/// commands to the GPU to share the common initial code for locking and final
/// code for actually submitting the commands to `wgpu_hal`:
///
/// - [`Queue::submit`] just submits user-constructed [`CommandBuffer`]s.
///
/// - [`Queue::prepare_surface_texture_for_present`] examines the surface
///   texture being presented, and submits deferred initialization commands and
///   barriers to get it ready.
///
/// - [`Queue::flush_writes_for_buffer`] and [`Queue::flush_pending_writes`]
///   simply submit the operations already staged in [`Queue::pending_writes`].
///
/// Returned from [`Queue::allocate_submission`] and consumed by [`submit`].
/// These are internal APIs used in `Queue::submit` and other places within
/// `wgpu-core` that need to submit work.
///
/// [`submit`]: PendingSubmission::submit
/// [`executions`]: PendingSubmission::executions
/// [`surface_textures`]: PendingSubmission::surface_textures
pub(crate) struct PendingSubmission<'a> {
    queue: &'a Queue,

    // These lock guards must appear in this struct in the order given.
    //
    // The instrumented locks in [`lock::ranked`] require that locks be acquired
    // and released in a stack-like order. Since `rank::DEVICE_COMMAND_INDICES`
    // follows `rank::DEVICE_SNATCHABLE_LOCK`, the lock on
    // `Device::command_indices` must be released before the lock on
    // `Device::snatchable_lock`. Rust drops struct members from first to last,
    // so this ordering of fields ensures the order we want.
    /// A guard for the lock on `Device::command_indices`.
    command_index_guard: RwLockWriteGuard<'a, CommandIndices>,

    /// A guard for the lock on `Device::snatchable_lock`.
    snatch_guard: SnatchGuard<'a>,

    /// Command buffers to be submitted, along with trackers for the resources
    /// they use.
    pub executions: Vec<EncoderInFlight>,

    /// Surface textures referenced by command buffers in this submission.
    ///
    /// These need to be passed to [`wgpu_hal::Queue::submit`], which
    /// requires that the list contains no duplicates, so we store them in a
    /// `HashMap` keyed by `SurfaceTexture` address.
    surface_textures: FastHashMap<*const Texture, Arc<Texture>>,

    /// The index this submission has been assigned.
    pub index: SubmissionIndex,
}

pub(crate) struct SubmissionResult<'a> {
    pub snatch_guard: SnatchGuard<'a>,
}

impl<'a> PendingSubmission<'a> {
    fn submit(
        self,
        pending_writes: MutexGuard<'a, PendingWrites>,
    ) -> Result<SubmissionResult<'a>, DeviceError> {
        self.queue.submit_pending_submission(pending_writes, self)
    }
}

//TODO: move out common parts of write_xxx.

impl Queue {
    pub(crate) fn write_buffer_inner(
        &self,
        buffer: Arc<Buffer>,
        buffer_offset: wgt::BufferAddress,
        data: &[u8],
    ) -> Result<(), QueueWriteError> {
        profiling::scope!("Queue::write_buffer");
        api_log!("Queue::write_buffer");

        #[cfg(feature = "trace")]
        if let Some(ref mut trace) = *self.device.trace.lock() {
            use crate::device::trace::DataKind;
            let size = data.len() as u64;
            let data = trace.make_binary(DataKind::Bin, data);
            trace.add(Action::WriteBuffer {
                id: buffer.to_trace(),
                data,
                offset: buffer_offset,
                size,
                queued: true,
            });
        }

        buffer.check_is_valid()?;
        self.device.check_is_valid()?;

        let data_size = data.len() as wgt::BufferAddress;

        self.same_device_as(buffer.as_ref())?;

        let data_size = if let Some(data_size) = wgt::BufferSize::new(data_size) {
            data_size
        } else {
            // even though a zero-length write is a no-op and no copy operation will occur,
            // we must still validate the copy operation. This ensures that invalid
            // API calls—like writing to a mapped buffer or out-of-bounds offsets—are
            // caught consistently, even if no data is actually moved.
            self.validate_write_buffer_impl(buffer.as_ref(), buffer_offset, 0)?;

            log::trace!("Ignoring write_buffer of size 0");
            return Ok(());
        };

        // Platform validation requires that the staging buffer always be
        // freed, even if an error occurs. All paths from here must call
        // `device.pending_writes.consume`.
        let mut staging_buffer = StagingBuffer::new(&self.device, data_size)?;

        let staging_buffer = {
            profiling::scope!("copy");
            staging_buffer.write_exact(data);
            staging_buffer.flush()
        };

        let snatch_guard = self.device.snatchable_lock.read();
        let mut pending_writes = self.pending_writes.lock();

        let result = self.write_staging_buffer_impl(
            &snatch_guard,
            &mut pending_writes,
            &staging_buffer,
            buffer,
            buffer_offset,
        );

        pending_writes.consume(staging_buffer);

        result
    }

    pub fn write_buffer(
        &self,
        buffer: Arc<Buffer>,
        buffer_offset: wgt::BufferAddress,
        data: &[u8],
    ) {
        if let Err(error) = self.write_buffer_inner(buffer, buffer_offset, data) {
            self.device
                .handle_error(error, Some(self.label()), "Queue::write_buffer");
        }
    }

    pub fn create_staging_buffer(
        &self,
        buffer_size: wgt::BufferSize,
    ) -> Result<(StagingBuffer, NonNull<u8>), QueueWriteError> {
        profiling::scope!("Queue::create_staging_buffer");
        resource_log!("Queue::create_staging_buffer");

        self.device.check_is_valid()?;

        let staging_buffer = StagingBuffer::new(&self.device, buffer_size)?;
        let ptr = unsafe { staging_buffer.ptr() };

        Ok((staging_buffer, ptr))
    }

    pub fn write_staging_buffer(
        &self,
        buffer: Arc<Buffer>,
        buffer_offset: wgt::BufferAddress,
        staging_buffer: StagingBuffer,
    ) -> Result<(), QueueWriteError> {
        profiling::scope!("Queue::write_staging_buffer");

        buffer.check_is_valid()?;
        self.device.check_is_valid()?;

        // At this point, we have taken ownership of the staging_buffer from the
        // user. Platform validation requires that the staging buffer always
        // be freed, even if an error occurs. All paths from here must call
        // `device.pending_writes.consume`.
        let staging_buffer = staging_buffer.flush();

        let snatch_guard = self.device.snatchable_lock.read();
        let mut pending_writes = self.pending_writes.lock();

        let result = self.write_staging_buffer_impl(
            &snatch_guard,
            &mut pending_writes,
            &staging_buffer,
            buffer,
            buffer_offset,
        );

        pending_writes.consume(staging_buffer);

        result
    }

    pub fn validate_write_buffer(
        &self,
        buffer: Arc<Buffer>,
        buffer_offset: u64,
        buffer_size: wgt::BufferSize,
    ) -> Result<(), QueueWriteError> {
        profiling::scope!("Queue::validate_write_buffer");

        self.device.check_is_valid()?;
        buffer.check_is_valid()?;

        self.validate_write_buffer_impl(&buffer, buffer_offset, buffer_size.into())?;

        Ok(())
    }

    fn validate_write_buffer_impl(
        &self,
        buffer: &Buffer,
        buffer_offset: u64,
        buffer_size: u64,
    ) -> Result<(), TransferError> {
        if !matches!(&*buffer.map_state.read(), BufferMapState::Idle) {
            return Err(TransferError::BufferNotAvailable);
        }
        buffer.check_usage(wgt::BufferUsages::COPY_DST)?;
        if !buffer_size.is_multiple_of(wgt::COPY_BUFFER_ALIGNMENT) {
            return Err(TransferError::UnalignedCopySize(buffer_size));
        }
        if !buffer_offset.is_multiple_of(wgt::COPY_BUFFER_ALIGNMENT) {
            return Err(TransferError::UnalignedBufferOffset(buffer_offset));
        }

        if buffer_offset > buffer.size {
            return Err(TransferError::BufferStartOffsetOverrun {
                start_offset: buffer_offset,
                buffer_size: buffer.size,
                side: CopySide::Destination,
            });
        }
        if buffer_size > buffer.size - buffer_offset {
            return Err(TransferError::BufferEndOffsetOverrun {
                start_offset: buffer_offset,
                size: buffer_size,
                buffer_size: buffer.size,
                side: CopySide::Destination,
            });
        }

        Ok(())
    }

    fn write_staging_buffer_impl(
        &self,
        snatch_guard: &SnatchGuard,
        pending_writes: &mut PendingWrites,
        staging_buffer: &FlushedStagingBuffer,
        buffer: Arc<Buffer>,
        buffer_offset: u64,
    ) -> Result<(), QueueWriteError> {
        self.device.check_is_valid()?;

        let transition = {
            let mut trackers = self.device.trackers.lock();
            trackers
                .buffers
                .set_single(&buffer, wgt::BufferUses::COPY_DST)
        };

        let dst_raw = buffer.try_raw(snatch_guard)?;

        self.same_device_as(buffer.as_ref())?;

        self.validate_write_buffer_impl(&buffer, buffer_offset, staging_buffer.size.into())?;

        let region = hal::BufferCopy {
            src_offset: 0,
            dst_offset: buffer_offset,
            size: staging_buffer.size,
        };
        // The staging buffer's own `MAP_WRITE` -> `COPY_SRC` transition is
        // hoisted by `PendingWrites::consume`, which our caller invokes.
        let inline_transition = pending_writes.hoist_buffer_barrier(&buffer, transition);
        let encoder = pending_writes.activate();
        unsafe {
            if let Some(transition) = inline_transition {
                encoder.transition_buffers(&[transition.into_hal(&buffer, snatch_guard)]);
            }
            encoder.copy_buffer_to_buffer(staging_buffer.raw(), dst_raw, &[region]);
        }

        pending_writes.insert_buffer(&buffer);

        // Ensure the overwritten bytes are marked as initialized so
        // they don't need to be nulled prior to mapping or binding.
        {
            buffer
                .initialization_status
                .write()
                .drain(buffer_offset..(buffer_offset + staging_buffer.size.get()));
        }

        Ok(())
    }

    pub fn write_texture_inner(
        &self,
        destination: wgt::TexelCopyTextureInfo<Arc<Texture>>,
        data: &[u8],
        data_layout: &wgt::TexelCopyBufferLayout,
        size: &wgt::Extent3d,
    ) -> Result<(), QueueWriteError> {
        profiling::scope!("Queue::write_texture");
        api_log!("Queue::write_texture");

        #[cfg(feature = "trace")]
        if let Some(ref mut trace) = *self.device.trace.lock() {
            use crate::device::trace::DataKind;
            let data = trace.make_binary(DataKind::Bin, data);
            trace.add(Action::WriteTexture {
                to: destination.to_trace(),
                data,
                layout: *data_layout,
                size: *size,
            });
        }

        self.device.check_is_valid()?;

        let dst = destination.texture;
        let destination = wgt::TexelCopyTextureInfo {
            texture: (),
            mip_level: destination.mip_level,
            origin: destination.origin,
            aspect: destination.aspect,
        };

        self.same_device_as(dst.as_ref())?;

        dst.check_valid()?;

        dst.check_usage(wgt::TextureUsages::COPY_DST)
            .map_err(TransferError::MissingTextureUsage)?;

        // Note: Doing the copy range validation early is important because ensures that the
        // dimensions are not going to cause overflow in other parts of the validation.
        let CopyRange {
            hal_copy_extent,
            hal_base: dst_base,
            array_layer_count,
            selector,
        } = validate_texture_copy_range(&destination, &dst.desc, CopySide::Destination, size)?;

        validate_texture_copy_dst_format(dst.desc.format, destination.aspect)?;

        validate_texture_buffer_copy(
            &destination,
            dst_base.aspect,
            &dst.desc,
            data_layout,
            false, // alignment not required for buffer offset or bytes per row
            self.device.features,
        )?;

        // Note: `_source_bytes_per_array_layer` is ignored since we
        // have a staging copy, and it can have a different value.
        let (required_bytes_in_copy, _source_bytes_per_array_layer, _) =
            validate_linear_texture_data(
                data_layout,
                dst.desc.format,
                destination.aspect,
                data.len() as wgt::BufferAddress,
                CopySide::Source,
                size,
            )?;

        if dst.desc.format.is_depth_stencil_format() {
            self.device
                .require_downlevel_flags(wgt::DownlevelFlags::DEPTH_TEXTURE_AND_BUFFER_COPIES)
                .map_err(TransferError::from)?;
        }

        let snatch_guard = self.device.snatchable_lock.read();

        let dst_raw = dst.try_inner(&snatch_guard)?.raw();

        // This must happen after parameter validation (so that errors are reported
        // as required by the spec), but before any side effects.
        if size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
            log::trace!("Ignoring write_texture of size 0");
            return Ok(());
        }

        let mut pending_writes = self.pending_writes.lock();
        let encoder = pending_writes.activate();

        // If the copy does not fully cover the layers, we need to initialize to
        // zero *first* as we don't keep track of partial texture layer inits.
        //
        // Strictly speaking we only need to clear the areas of a layer
        // untouched, but this would get increasingly messy.
        let init_layer_range = if dst.desc.dimension == wgt::TextureDimension::D3 {
            // volume textures don't have a layer range as array volumes aren't supported
            0..1
        } else {
            destination.origin.z..destination.origin.z + size.depth_or_array_layers
        };
        let layer_ranges_to_clear = {
            let mut dst_initialization_status = dst.initialization_status.write();
            if dst_initialization_status.mips[destination.mip_level as usize]
                .check(init_layer_range.clone())
                .is_some()
            {
                if has_copy_partial_init_tracker_coverage(size, &destination, &dst.desc) {
                    dst_initialization_status.mips[destination.mip_level as usize]
                        .drain(init_layer_range)
                        .collect::<Vec<core::ops::Range<u32>>>()
                } else {
                    dst_initialization_status.mips[destination.mip_level as usize]
                        .drain(init_layer_range);
                    vec![]
                }
            } else {
                vec![]
            }
        };
        if !layer_ranges_to_clear.is_empty() {
            let mut trackers = self.device.trackers.lock();
            for layer_range in layer_ranges_to_clear {
                crate::command::clear_texture(
                    &dst,
                    TextureInitRange {
                        mip_range: destination.mip_level..(destination.mip_level + 1),
                        layer_range,
                    },
                    None,
                    encoder,
                    &mut trackers.textures,
                    &self.device.alignments,
                    self.device.zero_buffer.as_ref(),
                    &snatch_guard,
                    self.device.instance_flags,
                )
                .map_err(QueueWriteError::from)?;
            }
        }

        let (block_width, block_height) = dst.desc.format.block_dimensions();
        let width_in_blocks = size.width / block_width;
        let height_in_blocks = size.height / block_height;

        let block_size = dst
            .desc
            .format
            .block_copy_size(Some(destination.aspect))
            .unwrap();
        let bytes_in_last_row = width_in_blocks * block_size;

        let bytes_per_row = data_layout.bytes_per_row.unwrap_or(bytes_in_last_row);
        let rows_per_image = data_layout.rows_per_image.unwrap_or(height_in_blocks);

        let bytes_per_row_alignment = get_lowest_common_denom(
            self.device.alignments.buffer_copy_pitch.get() as u32,
            block_size,
        );
        assert!(u32::MAX - bytes_in_last_row >= bytes_per_row_alignment);
        let stage_bytes_per_row = wgt::math::align_to(bytes_in_last_row, bytes_per_row_alignment);

        // Platform validation requires that the staging buffer always be
        // freed, even if an error occurs. All paths from here must call
        // `device.pending_writes.consume`.
        let staging_buffer = if stage_bytes_per_row == bytes_per_row {
            profiling::scope!("copy aligned");
            // Fast path if the data is already being aligned optimally.
            let stage_size = wgt::BufferSize::new(required_bytes_in_copy).unwrap();
            let mut staging_buffer = StagingBuffer::new(&self.device, stage_size)?;
            staging_buffer
                .write_exact(&data[data_layout.offset as usize..][..stage_size.get() as usize]);
            staging_buffer
        } else {
            profiling::scope!("copy chunked");
            // Copy row by row into the optimal alignment.
            let block_rows_in_copy = u64::from(size.depth_or_array_layers - 1)
                * u64::from(rows_per_image)
                + u64::from(height_in_blocks);
            // The copy size was validated against the source buffer, however,
            // `stage_bytes_per_row` can differ, so let's be paranoid.
            let stage_size = u64::from(stage_bytes_per_row)
                .checked_mul(block_rows_in_copy)
                .and_then(wgt::BufferSize::new)
                .unwrap();
            let mut staging_buffer = StagingBuffer::new(&self.device, stage_size)?;
            for layer in 0..u64::from(size.depth_or_array_layers) {
                let rows_offset = layer * u64::from(rows_per_image);
                for row in rows_offset..rows_offset + u64::from(height_in_blocks) {
                    let src_offset = data_layout.offset + row * u64::from(bytes_per_row);
                    let dst_offset = row * u64::from(stage_bytes_per_row);
                    unsafe {
                        staging_buffer.write_with_offset(
                            data,
                            src_offset as isize,
                            dst_offset as isize,
                            bytes_in_last_row as usize,
                        )
                    }
                }
            }
            staging_buffer
        };

        let staging_buffer = staging_buffer.flush();

        let regions = (0..array_layer_count)
            .map(|array_layer_offset| {
                let mut texture_base = dst_base.clone();
                texture_base.array_layer += array_layer_offset;
                hal::BufferTextureCopy {
                    buffer_layout: wgt::TexelCopyBufferLayout {
                        offset: array_layer_offset as u64
                            * rows_per_image as u64
                            * stage_bytes_per_row as u64,
                        bytes_per_row: Some(stage_bytes_per_row),
                        rows_per_image: Some(rows_per_image),
                    },
                    texture_base,
                    size: hal_copy_extent,
                }
            })
            .collect::<Vec<_>>();

        {
            let mut trackers = self.device.trackers.lock();
            let transition =
                trackers
                    .textures
                    .set_single(&dst, selector, wgt::TextureUses::COPY_DST);
            let texture_barriers = transition
                .map(|pending| pending.into_hal(dst_raw))
                .collect::<Vec<_>>();

            // The staging buffer's `MAP_WRITE` -> `COPY_SRC` transition is
            // hoisted to the front of the batch by `PendingWrites::consume`,
            // below.
            unsafe {
                encoder.transition_textures(&texture_barriers);
                encoder.copy_buffer_to_texture(staging_buffer.raw(), dst_raw, &regions);
            }
        }

        pending_writes.consume(staging_buffer);
        pending_writes.insert_texture(&dst);

        Ok(())
    }

    pub fn write_texture(
        &self,
        destination: wgt::TexelCopyTextureInfo<Arc<Texture>>,
        data: &[u8],
        data_layout: &wgt::TexelCopyBufferLayout,
        size: &wgt::Extent3d,
    ) {
        if let Err(error) = self.write_texture_inner(destination, data, data_layout, size) {
            self.device
                .handle_error(error, Some(self.label()), "Queue::write_texture");
        }
    }

    #[cfg(webgl)]
    pub fn copy_external_image_to_texture(
        &self,
        source: &wgt::CopyExternalImageSourceInfo,
        destination: wgt::CopyExternalImageDestInfo<Arc<Texture>>,
        size: wgt::Extent3d,
    ) -> Result<(), QueueWriteError> {
        use crate::conv;

        profiling::scope!("Queue::copy_external_image_to_texture");

        self.device.check_is_valid()?;

        let mut needs_flag = false;
        // `OffscreenCanvas` needs no downlevel flag: WebGL2's `texSubImage2D`
        // accepts it as a `TexImageSource` and the gles backend uploads it the
        // same way as `HTMLCanvasElement`.
        needs_flag |= source.origin != wgt::Origin2d::ZERO;
        needs_flag |= destination.color_space != wgt::PredefinedColorSpace::Srgb;
        #[allow(clippy::bool_comparison)]
        if matches!(source.source, wgt::ExternalImageSource::ImageBitmap(_)) {
            needs_flag |= source.flip_y != false;
            needs_flag |= destination.premultiplied_alpha != false;
        }

        if needs_flag {
            self.device
                .require_downlevel_flags(wgt::DownlevelFlags::UNRESTRICTED_EXTERNAL_TEXTURE_COPIES)
                .map_err(TransferError::from)?;
        }

        let src_width = source.source.width();
        let src_height = source.source.height();

        let dst = destination.texture;
        let premultiplied_alpha = destination.premultiplied_alpha;
        let destination = wgt::TexelCopyTextureInfo {
            texture: (),
            mip_level: destination.mip_level,
            origin: destination.origin,
            aspect: destination.aspect,
        };

        dst.check_valid()?;

        if !conv::is_valid_external_image_copy_dst_texture_format(dst.desc.format) {
            return Err(
                TransferError::ExternalCopyToForbiddenTextureFormat(dst.desc.format).into(),
            );
        }
        if dst.desc.dimension != wgt::TextureDimension::D2 {
            return Err(TransferError::InvalidDimensionExternal.into());
        }
        dst.check_usage(wgt::TextureUsages::COPY_DST | wgt::TextureUsages::RENDER_ATTACHMENT)
            .map_err(TransferError::MissingTextureUsage)?;
        if dst.desc.sample_count != 1 {
            return Err(TransferError::InvalidSampleCount {
                sample_count: dst.desc.sample_count,
            }
            .into());
        }

        if source.origin.x > src_width || src_width - source.origin.x < size.width {
            return Err(TransferError::TextureOverrun {
                start_offset: source.origin.x,
                end_offset: source.origin.x.saturating_add(size.width),
                texture_size: src_width,
                dimension: crate::resource::TextureErrorDimension::X,
                side: CopySide::Source,
                plane: None,
            }
            .into());
        }
        if source.origin.y > src_height || src_height - source.origin.y < size.height {
            return Err(TransferError::TextureOverrun {
                start_offset: source.origin.y,
                end_offset: source.origin.y.saturating_add(size.height),
                texture_size: src_height,
                dimension: crate::resource::TextureErrorDimension::Y,
                side: CopySide::Source,
                plane: None,
            }
            .into());
        }
        if size.depth_or_array_layers != 1 {
            return Err(TransferError::TextureOverrun {
                start_offset: 0,
                end_offset: size.depth_or_array_layers,
                texture_size: 1,
                dimension: crate::resource::TextureErrorDimension::Z,
                side: CopySide::Source,
                plane: None,
            }
            .into());
        }

        // Note: Doing the copy range validation early is important because ensures that the
        // dimensions are not going to cause overflow in other parts of the validation.
        let CopyRange {
            hal_copy_extent,
            hal_base: dst_base,
            array_layer_count: _,
            selector,
        } = validate_texture_copy_range(&destination, &dst.desc, CopySide::Destination, &size)?;

        // Ensured by is_valid_external_image_copy_dst_texture_format.
        assert!(dst_base.aspect == hal::FormatAspects::COLOR);

        let snatch_guard = self.device.snatchable_lock.read();

        let dst_raw = dst.try_raw(&snatch_guard)?;

        // This must happen after parameter validation (so that errors are reported
        // as required by the spec), but before any side effects.
        if size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
            log::trace!("Ignoring copy_external_image_to_texture of size 0");
            return Ok(());
        }

        let mut pending_writes = self.pending_writes.lock();
        let encoder = pending_writes.activate();

        // If the copy does not fully cover the layers, we need to initialize to
        // zero *first* as we don't keep track of partial texture layer inits.
        //
        // Strictly speaking we only need to clear the areas of a layer
        // untouched, but this would get increasingly messy.
        let init_layer_range = if dst.desc.dimension == wgt::TextureDimension::D3 {
            // volume textures don't have a layer range as array volumes aren't supported
            0..1
        } else {
            destination.origin.z..destination.origin.z + size.depth_or_array_layers
        };
        let layer_ranges_to_clear = {
            let mut dst_initialization_status = dst.initialization_status.write();
            if dst_initialization_status.mips[destination.mip_level as usize]
                .check(init_layer_range.clone())
                .is_some()
            {
                if has_copy_partial_init_tracker_coverage(&size, &destination, &dst.desc) {
                    dst_initialization_status.mips[destination.mip_level as usize]
                        .drain(init_layer_range)
                        .collect::<Vec<core::ops::Range<u32>>>()
                } else {
                    dst_initialization_status.mips[destination.mip_level as usize]
                        .drain(init_layer_range);
                    vec![]
                }
            } else {
                vec![]
            }
        };
        if !layer_ranges_to_clear.is_empty() {
            let mut trackers = self.device.trackers.lock();
            for layer_range in layer_ranges_to_clear {
                crate::command::clear_texture(
                    &dst,
                    TextureInitRange {
                        mip_range: destination.mip_level..(destination.mip_level + 1),
                        layer_range,
                    },
                    None,
                    encoder,
                    &mut trackers.textures,
                    &self.device.alignments,
                    self.device.zero_buffer.as_ref(),
                    &snatch_guard,
                    self.device.instance_flags,
                )
                .map_err(QueueWriteError::from)?;
            }
        }

        let regions = hal::TextureCopy {
            src_base: hal::TextureCopyBase {
                mip_level: 0,
                array_layer: 0,
                origin: source.origin.to_3d(0),
                aspect: hal::FormatAspects::COLOR,
            },
            dst_base,
            size: hal_copy_extent,
        };

        let mut trackers = self.device.trackers.lock();
        let transitions = trackers
            .textures
            .set_single(&dst, selector, wgt::TextureUses::COPY_DST);

        // `copy_external_image_to_texture` is exclusive to the WebGL backend.
        // Don't go through the `DynCommandEncoder` abstraction and directly to the WebGL backend.
        let encoder_webgl = encoder
            .as_any_mut()
            .downcast_mut::<hal::gles::CommandEncoder>()
            .unwrap();
        let dst_raw_webgl = dst_raw
            .as_any()
            .downcast_ref::<hal::gles::Texture>()
            .unwrap();
        let transitions_webgl = transitions.map(|pending| {
            let dyn_transition = pending.into_hal(dst_raw);
            hal::TextureBarrier {
                texture: dst_raw_webgl,
                range: dyn_transition.range,
                usage: dyn_transition.usage,
                queue_family_ownership_transfer: None,
            }
        });

        use hal::CommandEncoder as _;
        unsafe {
            encoder_webgl.transition_textures(transitions_webgl);
            encoder_webgl.copy_external_image_to_texture(
                source,
                dst_raw_webgl,
                premultiplied_alpha,
                core::iter::once(regions),
            );
        }

        pending_writes.insert_texture(&dst);

        Ok(())
    }

    /// Flush `PendingWrites` if it contains a write to `buffer`.
    pub fn flush_writes_for_buffer(
        &self,
        buffer: &Arc<Buffer>,
        snatch_guard: SnatchGuard,
    ) -> Result<(), BufferAccessError> {
        let submission = self.allocate_submission(snatch_guard)?;

        let pending_writes = self.pending_writes.lock();
        if !pending_writes.contains_buffer(buffer) {
            return Ok(());
        }

        submission.submit(pending_writes)?;

        Ok(())
    }

    fn flush_pending_writes(&self) -> Result<Option<SubmissionIndex>, DeviceError> {
        let snatch_guard = self.device.snatchable_lock.read();
        let submission = self.allocate_submission(snatch_guard)?;
        let submit_index = submission.index;
        let pending_writes = self.pending_writes.lock();
        if pending_writes.is_recording {
            submission.submit(pending_writes)?;
            Ok(Some(submit_index))
        } else {
            Ok(None)
        }
    }

    #[cfg(feature = "trace")]
    fn trace_submission(
        &self,
        submit_index: SubmissionIndex,
        commands: Vec<crate::command::Command<crate::command::PointerReferences>>,
    ) {
        if let Some(ref mut trace) = *self.device.trace.lock() {
            trace.add(Action::Submit(submit_index, commands));
        }
    }

    #[cfg(feature = "trace")]
    fn trace_failed_submission(
        &self,
        submit_index: SubmissionIndex,
        commands: Option<Vec<crate::command::Command<crate::command::PointerReferences>>>,
        error: String,
    ) {
        if let Some(ref mut trace) = *self.device.trace.lock() {
            trace.add(Action::FailedCommands {
                commands,
                failed_at_submit: Some(submit_index),
                error,
            });
        }
    }

    fn submit_inner(
        &self,
        command_buffers: &[Arc<CommandBuffer>],
    ) -> Result<SubmissionIndex, Box<(Option<SubmissionIndex>, QueueSubmitError)>> {
        profiling::scope!("Queue::submit");
        api_log!("Queue::submit");

        let snatch_guard = self.device.snatchable_lock.read();
        let mut submission = self
            .allocate_submission(snatch_guard)
            .map_err(|e| (None, e.into()))?;
        let submit_index = submission.index;

        // If we encounter an error after we have started updating global state and before
        // successful submission, we must lose the device to avoid continuing with
        // potentially inaccurate resource state.
        let mut lose_device_on_error = false;
        let mut successfully_submitted = false;

        let res = 'error: {
            let mut used_surface_textures = track::TextureUsageScope::default();
            let mut baked_command_buffers = Vec::with_capacity(command_buffers.len());

            if !command_buffers.is_empty() {
                profiling::scope!("prepare");

                let mut first_error = None;

                // We are required to invalidate all command buffers in both the success and
                // failure paths, so we `continue` after errors, and disallow `?`.
                #[deny(clippy::question_mark_used)]
                for command_buffer in command_buffers {
                    profiling::scope!("process command buffer");

                    // we reset the used surface textures every time we use
                    // it, so make sure to set_size on it.
                    used_surface_textures.set_size(self.device.tracker_indices.textures.size());

                    // Anything other than our own submission work in the remainder of this
                    // function that attempts to use the WebGPU command buffer after this
                    // point, will find it vacant (invalid), and produce an error.
                    #[cfg_attr(not(feature = "trace"), expect(unused_mut))]
                    let mut cmd_buf_data = command_buffer.take_finished();

                    if first_error.is_some() {
                        continue;
                    }

                    #[cfg(feature = "trace")]
                    let trace_commands = cmd_buf_data
                        .as_mut()
                        .ok()
                        .and_then(|data| mem::take(&mut data.trace_commands));

                    let baked = match cmd_buf_data {
                        Ok(cmd_buf_data) => {
                            let res = validate_command_buffer(
                                command_buffer,
                                self,
                                &cmd_buf_data,
                                &submission.snatch_guard,
                                &mut submission.surface_textures,
                                &mut used_surface_textures,
                                &mut submission.command_index_guard,
                            );
                            if let Err(err) = res {
                                #[cfg(feature = "trace")]
                                self.trace_failed_submission(
                                    submit_index,
                                    trace_commands,
                                    err.to_string(),
                                );
                                first_error.get_or_insert(err);
                                continue;
                            }

                            #[cfg(feature = "trace")]
                            if let Some(commands) = trace_commands {
                                self.trace_submission(submit_index, commands);
                            }

                            cmd_buf_data
                                .set_acceleration_structure_dependencies(&submission.snatch_guard);
                            cmd_buf_data.into_baked_commands()
                        }
                        Err(err) => {
                            #[cfg(feature = "trace")]
                            self.trace_failed_submission(
                                submit_index,
                                trace_commands,
                                err.to_string(),
                            );
                            first_error.get_or_insert(err.into());
                            continue;
                        }
                    };

                    baked_command_buffers.push(baked);
                }

                if let Some(first_error) = first_error {
                    break 'error Err(first_error);
                }

                // At this point we have validated all the command buffers, and we start
                // making updates to global state. If we fail between here and successful
                // submission, we must lose the device, or else we could leave that global
                // state inaccurate or inconsistent.
                //
                // At time of writing, there were two kinds of errors that can occur in
                // this stage:
                //  - `hal` command encoding errors. These produce device loss in
                //    `handle_hal_error`, independent of what we do here.
                //  - Errors from texture initialization. The error cases that
                //    can actually occur should also be encoder errors, but we map
                //    everything to device loss, just in case.
                lose_device_on_error = true;

                // Note: locking the trackers has to be done after the storages
                let mut trackers = self.device.trackers.lock();

                for mut baked in baked_command_buffers {
                    profiling::scope!("process baked commands");

                    if let Err(e) = baked
                        .process_deferred_query_set_resolves(&self.device, &submission.snatch_guard)
                    {
                        break 'error Err(e.into());
                    }

                    let no_op_transitions = self.device.raw().has_no_op_transitions();

                    // execute resource transitions
                    if !no_op_transitions {
                        if let Err(e) = baked.encoder.open_transit() {
                            break 'error Err(e.into());
                        }
                    }

                    if let Err(e) =
                        baked.initialize_buffer_memory(&mut trackers, &submission.snatch_guard)
                    {
                        break 'error Err(e.into());
                    }

                    let depth_slice_discards = match baked.initialize_texture_memory(
                        &mut trackers,
                        &self.device,
                        &submission.snatch_guard,
                    ) {
                        Ok(discards) => discards,
                        Err(e) => {
                            break 'error Err(QueueSubmitError::CommandEncoder(
                                CommandEncoderError::Clear(e),
                            ));
                        }
                    };

                    //Note: stateless trackers are not merged:
                    // device already knows these resources exist.
                    if no_op_transitions {
                        CommandEncoder::skip_barriers_from_device_tracker(
                            &mut trackers,
                            &baked.trackers,
                            &submission.snatch_guard,
                        );
                    } else {
                        CommandEncoder::insert_barriers_from_device_tracker(
                            baked.encoder.raw.as_mut(),
                            &mut trackers,
                            &baked.trackers,
                            &submission.snatch_guard,
                        );
                    }

                    if baked.encoder.is_open {
                        if let Err(e) = baked.encoder.close_and_push_front() {
                            break 'error Err(e.into());
                        }
                    }

                    if !depth_slice_discards.is_empty() || !used_surface_textures.is_empty() {
                        if no_op_transitions && depth_slice_discards.is_empty() {
                            // Transition surface textures into `Present` state in the tracker
                            // without opening an empty command encoder or allocating barriers.
                            trackers
                                .textures
                                .set_from_usage_scope_and_drain_transitions(
                                    &used_surface_textures,
                                    &submission.snatch_guard,
                                )
                                .for_each(drop);
                        } else {
                            if let Err(e) = baked.encoder.open_pass(hal_label(
                                Some("(wgpu internal) Finalize"),
                                self.device.instance_flags,
                            )) {
                                break 'error Err(e.into());
                            }

                            if let Err(e) = baked.initialize_discarded_depth_slices(
                                depth_slice_discards,
                                &mut trackers,
                                &self.device,
                                &submission.snatch_guard,
                            ) {
                                break 'error Err(QueueSubmitError::CommandEncoder(
                                    CommandEncoderError::Clear(e),
                                ));
                            }

                            // Transition surface textures into `Present` state.
                            // Note: we could technically do it after all of the command buffers,
                            // but here we have a command encoder by hand, so it's easier to use it.
                            if no_op_transitions {
                                trackers
                                    .textures
                                    .set_from_usage_scope_and_drain_transitions(
                                        &used_surface_textures,
                                        &submission.snatch_guard,
                                    )
                                    .for_each(drop);
                            } else {
                                let texture_barriers = trackers
                                    .textures
                                    .set_from_usage_scope_and_drain_transitions(
                                        &used_surface_textures,
                                        &submission.snatch_guard,
                                    )
                                    .collect::<Vec<_>>();
                                unsafe {
                                    baked.encoder.raw.transition_textures(&texture_barriers);
                                };
                            }
                            if let Err(e) = baked.encoder.close() {
                                break 'error Err(e.into());
                            }
                        }
                        used_surface_textures = track::TextureUsageScope::default();
                    }

                    // done
                    submission.executions.push(EncoderInFlight {
                        inner: baked.encoder,
                        trackers: baked.trackers,
                        temp_resources: baked.temp_resources,
                        _indirect_draw_validation_resources: baked
                            .indirect_draw_validation_resources,
                        pending_buffers: FastHashMap::default(),
                        pending_textures: FastHashMap::default(),
                        pending_blas_s: FastHashMap::default(),
                        _pending_shader_binding_data: Vec::new(),
                    });
                }
            }

            let pending_writes = self.pending_writes.lock();

            let SubmissionResult { snatch_guard } = match submission.submit(pending_writes) {
                Ok(result) => result,
                Err(e) => break 'error Err(e.into()),
            };
            successfully_submitted = true;

            profiling::scope!("cleanup");

            // Failing in `Device::maintain` won't put resource state at risk, but returning
            // an error from a successful submission could be confusing, do we really want
            // to do that?
            lose_device_on_error = false;

            // This will schedule destruction of all resources that are no longer needed
            // by the user but used in the command stream, among other things.
            // `device.maintain` consumes and will release the snatch guard.
            let (closures, result) = self.device.maintain(wgt::PollType::Poll, snatch_guard);
            match result {
                Ok(status) => {
                    debug_assert!(matches!(
                        status,
                        wgt::PollStatus::QueueEmpty | wgt::PollStatus::Poll
                    ));
                }
                Err(WaitIdleError::Device(err)) => break 'error Err(QueueSubmitError::Queue(err)),
                Err(WaitIdleError::WrongSubmissionIndex(..)) => {
                    unreachable!("Cannot get WrongSubmissionIndex from Poll")
                }
                Err(WaitIdleError::Timeout) => unreachable!("Cannot get Timeout from Poll"),
            };

            Ok(closures)
        }; // 'error

        let callbacks = match res {
            Ok(ok) => ok,
            Err(e) => {
                if lose_device_on_error {
                    self.device.lose("submission failed");
                }
                return Err(Box::new((
                    successfully_submitted.then_some(submit_index),
                    e,
                )));
            }
        };

        // the closures should execute with nothing locked!
        callbacks.fire();

        self.device.lose_if_oom();

        api_log!("Queue::submit returned submit index {submit_index}");

        Ok(submit_index)
    }

    pub fn submit(&self, command_buffers: &[Arc<CommandBuffer>]) -> Option<SubmissionIndex> {
        match self.submit_inner(command_buffers) {
            Ok(submit_index) => Some(submit_index),
            Err(e) => {
                let (submit_index, e) = *e;
                self.device
                    .handle_error(e, Some(self.label()), "Queue::submit");
                submit_index
            }
        }
    }

    /// Allocate a submission index and prepare for a submission.
    ///
    /// This is an internal API used in [`Queue::submit`] and other places within
    /// `wgpu-core` that need to submit work.
    ///
    /// Returns the index and a [`PendingSubmission`].
    ///
    /// The caller passes in the already-acquired [`SnatchGuard`]. This function acquires
    /// the command index lock.
    ///
    /// The caller should update [`PendingSubmission::executions`] with details of the
    /// submission.
    ///
    /// To finalize and submit the submission, call [`PendingSubmission::submit`] (which is
    /// a convenience wrapper around [`Queue::submit_pending_submission`]).
    ///
    /// After calling this function and before submitting, the caller must acquire the
    /// pending writes lock, and pass it to `submit`.
    ///
    /// It is also acceptable to drop the `PendingSubmission` without submitting. This may
    /// be necessary when locks are required to access the state that determines whether a
    /// submission is needed.
    fn allocate_submission<'a>(
        &'a self,
        snatch_guard: SnatchGuard<'a>,
    ) -> Result<PendingSubmission<'a>, DeviceError> {
        let mut command_index_guard = self.device.command_indices.write();
        command_index_guard.active_submission_index += 1;
        let index = command_index_guard.active_submission_index;

        self.device.check_is_valid()?;

        let submission = PendingSubmission {
            queue: self,
            command_index_guard,
            snatch_guard,
            executions: Vec::new(),
            surface_textures: FastHashMap::default(),
            index,
        };

        Ok(submission)
    }

    /// Finalize and submit a [`PendingSubmission`] that was returned by
    /// [`Queue::allocate_submission`].
    ///
    /// This is an internal API used in `Queue::submit` and other places within
    /// `wgpu-core` that need to submit work. See [`Queue::allocate_submission`]
    /// for more details.
    ///
    /// This function:
    ///
    /// - Performs a HAL submission of the pending writes command
    ///   encoder and any other command encoders that were added to the
    ///   [`PendingSubmission`].
    /// - Advances `last_successful_submission_index` and registers the
    ///   submission with the lifetime tracker.
    /// - Returns a [`SubmissionResult`], which contains the snatch guard.
    fn submit_pending_submission<'a>(
        &self,
        mut pending_writes: MutexGuard<'_, PendingWrites>,
        prepared: PendingSubmission<'a>,
    ) -> Result<SubmissionResult<'a>, DeviceError> {
        let PendingSubmission {
            queue: _,
            snatch_guard,
            command_index_guard,
            mut executions,
            mut surface_textures,
            index: submit_index,
        } = prepared;

        let mut used_surface_textures = track::TextureUsageScope::default();
        used_surface_textures.set_size(self.device.tracker_indices.textures.size());
        for texture in pending_writes.dst_textures.values() {
            match texture.try_inner(&snatch_guard) {
                Ok(TextureInner::Native { .. }) => {}
                Ok(TextureInner::Surface { .. }) => {
                    // Compare the Arcs by pointer as Textures don't implement Eq
                    surface_textures.insert(Arc::as_ptr(texture), texture.clone());

                    unsafe {
                        used_surface_textures
                            .merge_single(texture, None, wgt::TextureUses::PRESENT)
                            .unwrap()
                    };
                }
                // The texture must not have been destroyed when its usage here was
                // encoded. If it was destroyed after that, then it was transferred
                // to `pending_writes.temp_resources` at the time of destruction, so
                // we are still okay to use it.
                Err(InvalidOrDestroyedResourceError::DestroyedResource(_)) => {}
                Err(InvalidOrDestroyedResourceError::InvalidResource(_)) => {
                    unreachable!()
                }
            }
        }

        if !used_surface_textures.is_empty() {
            let mut trackers = self.device.trackers.lock();

            let texture_barriers = trackers
                .textures
                .set_from_usage_scope_and_drain_transitions(&used_surface_textures, &snatch_guard)
                .collect::<Vec<_>>();
            unsafe {
                pending_writes
                    .command_encoder
                    .transition_textures(&texture_barriers);
            };
        }

        match pending_writes.pre_submit(
            &self.device.command_allocator,
            &self.device,
            self,
            &snatch_guard,
        ) {
            Ok(Some(pending_execution)) => {
                executions.insert(0, pending_execution);
            }
            Ok(None) => {}
            Err(e) => return Err(e),
        }
        let hal_command_buffers = executions
            .iter()
            .flat_map(|e| e.inner.list.iter().map(|b| b.as_ref()))
            .collect::<Vec<_>>();

        {
            let mut submit_surface_textures =
                SmallVec::<[&dyn hal::DynSurfaceTexture; 2]>::with_capacity(surface_textures.len());
            for texture in surface_textures.values() {
                let raw = match texture.try_inner(&snatch_guard).ok() {
                    Some(TextureInner::Surface { raw, .. }) => raw.as_ref(),
                    _ => unreachable!(),
                };
                submit_surface_textures.push(raw);
            }

            unsafe {
                self.raw().submit(
                    &hal_command_buffers,
                    &submit_surface_textures,
                    (self.device.fence.as_ref(), submit_index),
                )
            }
            .map_err(|e| self.device.handle_hal_error(e))?;

            // Submissions must have strictly increasing indices, so we must hold the
            // command index guard until we have submitted, to prevent another submission
            // from claiming the next index and reaching `submit` before we do.
            drop(pending_writes);

            // Advance the successful submission index.
            self.device
                .last_successful_submission_index
                .fetch_max(submit_index, Ordering::SeqCst);
        }

        // this will register the new submission to the life time tracker
        self.lock_life().track_submission(submit_index, executions);

        // `device.maintain` relies on being able to prevent new submissions by
        // using `command_index_guard` while also checking whether there are
        // no tracked submissions to guarantee no new submissions will happen
        // after a device is lost. This requires `command_index_guard` to be
        // held over `self.lock_life()`
        drop(command_index_guard);

        Ok(SubmissionResult { snatch_guard })
    }

    pub(crate) fn get_raw_timestamp_period(&self) -> f32 {
        unsafe { self.raw().get_timestamp_period() }
    }

    pub fn get_timestamp_period(&self) -> f32 {
        if self.device.timestamp_normalizer.get().unwrap().enabled() {
            return 1.0;
        }

        self.get_raw_timestamp_period()
    }

    /// `closure` is guaranteed to be called.
    pub fn on_submitted_work_done(
        &self,
        closure: SubmittedWorkDoneClosure,
    ) -> Option<SubmissionIndex> {
        api_log!("Queue::on_submitted_work_done");

        // A `DeviceError` means we're losing the device anyways, so we can ignore it here
        // (mostly to avoid a breaking change to the `on_submitted_work_done` signature
        // for an error case that it is unlikely the caller will be able to handle).
        let _: Result<_, DeviceError> = self.flush_pending_writes();

        self.lock_life().add_work_done_closure(closure)
    }

    #[allow(trivial_casts)]
    pub fn compact_blas(&self, blas: &Arc<Blas>) -> (Arc<Blas>, Option<CompactBlasError>) {
        api_log!(
            "Queue::compact_blas {:?}, {:?}",
            self as *const _,
            Arc::as_ptr(blas)
        );

        let (blas, error) = match self.compact_blas_inner(blas) {
            Ok(blas) => (blas, None),
            Err(err) => {
                let new_label = blas.label.clone() + " (compacted)";
                (
                    Blas::invalid(
                        self.device.clone(),
                        &BlasDescriptor {
                            label: Some(new_label.into()),
                            flags: blas.flags,
                            update_mode: blas.update_mode,
                        },
                    ),
                    Some(err),
                )
            }
        };

        // TODO: Tracing

        (blas, error)
    }

    pub(crate) fn compact_blas_inner(
        &self,
        blas: &Arc<Blas>,
    ) -> Result<Arc<Blas>, CompactBlasError> {
        profiling::scope!("Queue::compact_blas");
        api_log!("Queue::compact_blas");

        let new_label = blas.label.clone() + " (compacted)";

        self.device.check_is_valid()?;

        self.device.require_acceleration_structures()?;

        blas.check_is_valid()?;
        self.same_device_as(blas.as_ref())?;

        let device = blas.device.clone();

        let snatch_guard = device.snatchable_lock.read();

        let BlasCompactState::Ready { size } = *blas.compacted_state.lock() else {
            return Err(CompactBlasError::BlasNotReady);
        };

        let mut size_info = blas.size_info;
        size_info.acceleration_structure_size = size;

        let mut command_indices_lock = device.command_indices.write();
        let mut pending_writes = self.pending_writes.lock();
        let cmd_buf_raw = pending_writes.activate();

        let raw = unsafe {
            device
                .raw()
                .create_acceleration_structure(&hal::AccelerationStructureDescriptor {
                    label: hal_label(Some(&new_label), device.instance_flags),
                    size: size_info.acceleration_structure_size,
                    format: hal::AccelerationStructureFormat::BottomLevel,
                    allow_compaction: false,
                })
        }
        .map_err(DeviceError::from_hal)?;

        let src_raw = blas.try_raw(&snatch_guard)?;

        unsafe {
            cmd_buf_raw.copy_acceleration_structure_to_acceleration_structure(
                src_raw,
                raw.as_ref(),
                wgt::AccelerationStructureCopy::Compact,
            )
        };

        let handle = unsafe {
            device
                .raw()
                .get_acceleration_structure_device_address(raw.as_ref())
        };

        command_indices_lock.next_acceleration_structure_build_command_index += 1;
        let built_index =
            NonZeroU64::new(command_indices_lock.next_acceleration_structure_build_command_index)
                .unwrap();

        let new_blas = Arc::new(Blas {
            state: ResourceState::Valid(BlasState {
                raw: Snatchable::new(raw),
            }),
            device: device.clone(),
            size_info,
            sizes: blas.sizes.clone(),
            flags: blas.flags & !AccelerationStructureFlags::ALLOW_COMPACTION,
            update_mode: blas.update_mode,
            // Bypass the submit checks which update this because we don't submit this normally.
            built_index: RwLock::new(rank::BLAS_BUILT_INDEX, Some(built_index)),
            handle,
            label: new_label,
            tracking_data: TrackingData::new(blas.device.tracker_indices.blas_s.clone()),
            compaction_buffer: None,
            compacted_state: Mutex::new(rank::BLAS_COMPACTION_STATE, BlasCompactState::Compacted),
        });

        pending_writes.insert_blas(blas);
        pending_writes.insert_blas(&new_blas);

        // We should have no more errors after this because we have marked the command encoder as successful.
        let old_blas_size = blas.size_info.acceleration_structure_size;
        let new_blas_size = new_blas.size_info.acceleration_structure_size;

        api_log!("CommandEncoder::compact_blas {:?} (size: {old_blas_size}) -> {:?} (size: {new_blas_size})", Arc::as_ptr(blas), Arc::as_ptr(&new_blas));

        Ok(new_blas)
    }
}

fn validate_command_buffer(
    command_buffer: &CommandBuffer,
    queue: &Queue,
    cmd_buf_data: &crate::command::CommandBufferMutable,
    snatch_guard: &SnatchGuard,
    surface_textures: &mut FastHashMap<*const Texture, Arc<Texture>>,
    used_surface_textures: &mut track::TextureUsageScope,
    command_index_guard: &mut RwLockWriteGuard<CommandIndices>,
) -> Result<(), QueueSubmitError> {
    command_buffer.same_device_as(queue)?;

    {
        profiling::scope!("check resource state");

        {
            profiling::scope!("buffers");
            for buffer in cmd_buf_data.trackers.buffers.used_resources() {
                buffer.check_destroyed(snatch_guard)?;

                match *buffer.map_state.read() {
                    BufferMapState::Idle => (),
                    _ => return Err(QueueSubmitError::BufferStillMapped(buffer.error_ident())),
                }
            }
        }
        {
            profiling::scope!("textures");
            for texture in cmd_buf_data.trackers.textures.used_resources() {
                let should_extend = match texture.try_inner(snatch_guard)? {
                    TextureInner::Native { .. } => false,
                    TextureInner::Surface { .. } => {
                        // Compare the Arcs by pointer as Textures don't implement Eq.
                        surface_textures.insert(Arc::as_ptr(texture), texture.clone());

                        true
                    }
                };
                if should_extend {
                    unsafe {
                        used_surface_textures
                            .merge_single(texture, None, wgt::TextureUses::PRESENT)
                            .unwrap();
                    };
                }
            }
        }
        {
            profiling::scope!("query sets");
            for query_set in cmd_buf_data.trackers.query_sets.used_resources() {
                query_set.try_raw(snatch_guard)?;
            }
        }
        // WebGPU requires that we check every bind group referenced during
        // encoding, even ones that may have been replaced before being used.
        // TODO(<https://github.com/gfx-rs/wgpu/issues/8510>): Optimize this.
        {
            profiling::scope!("bind groups");
            for bind_group in &cmd_buf_data.trackers.bind_groups {
                // This checks the bind group and all resources it references.
                bind_group.try_raw(snatch_guard)?;
            }
        }

        if let Err(e) =
            cmd_buf_data.validate_acceleration_structure_actions(snatch_guard, command_index_guard)
        {
            return Err(e.into());
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "noop", feature = "wgsl"))]
mod no_op_transition_tests {
    use super::*;
    use crate::{
        command::{RenderPassColorAttachment, ResolvedRenderPassDescriptor},
        instance::Instance,
        resource::TextureViewDescriptor,
    };
    use alloc::borrow::Cow;

    fn create_noop_device_and_queue() -> (Arc<Device>, Arc<Queue>) {
        let instance = Instance::new(
            "test",
            wgt::InstanceDescriptor {
                backends: wgt::Backends::NOOP,
                backend_options: wgt::BackendOptions {
                    noop: wgt::NoopBackendOptions::enabled(),
                    ..Default::default()
                },
                ..wgt::InstanceDescriptor::new_without_display_handle()
            },
            None,
        );
        let adapter = instance
            .request_adapter(&wgt::RequestAdapterOptions::default(), wgt::Backends::NOOP)
            .unwrap();
        let (device, queue) = adapter
            .request_device(&wgt::DeviceDescriptor::default())
            .unwrap();
        assert!(device.raw().has_no_op_transitions());
        (device, queue)
    }

    #[test]
    fn skip_empty_transit_and_finalize_encoders_on_no_op_transitions() {
        let (device, queue) = create_noop_device_and_queue();

        let src = device.create_buffer(&wgt::BufferDescriptor {
            label: Some(Cow::Borrowed("src")),
            size: 16,
            usage: wgt::BufferUsages::COPY_SRC | wgt::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dst = device.create_buffer(&wgt::BufferDescriptor {
            label: Some(Cow::Borrowed("dst")),
            size: 16,
            usage: wgt::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // 1. First copy reads uninitialized `src`: lazy Transit encoder MUST open to clear `src`.
        let enc1 = device.create_command_encoder(&wgt::CommandEncoderDescriptor::default());
        enc1.copy_buffer_to_buffer(src.clone(), 0, dst.clone(), 0, Some(16));
        let cb1 = enc1.finish(&wgt::CommandBufferDescriptor::default());
        let mut baked1 = cb1.take_finished().unwrap().into_baked_commands();
        assert_eq!(baked1.encoder.list.len(), 1);
        {
            let snatch_guard = device.snatchable_lock.read();
            let mut trackers = device.trackers.lock();
            baked1
                .initialize_buffer_memory(&mut trackers, &snatch_guard)
                .unwrap();
            let discards = baked1
                .initialize_texture_memory(&mut trackers, &device, &snatch_guard)
                .unwrap();
            assert!(discards.is_empty());
            CommandEncoder::skip_barriers_from_device_tracker(
                &mut trackers,
                &baked1.trackers,
                &snatch_guard,
            );
            assert!(
                baked1.encoder.is_open,
                "uninitialized buffer must lazily open Transit encoder"
            );
            baked1.encoder.close_and_push_front().unwrap();
            assert_eq!(baked1.encoder.list.len(), 2);
        }

        // 2. Second copy uses already-initialized `src`: Transit encoder MUST NOT open.
        let enc2 = device.create_command_encoder(&wgt::CommandEncoderDescriptor::default());
        enc2.copy_buffer_to_buffer(src, 0, dst, 0, Some(16));
        let cb2 = enc2.finish(&wgt::CommandBufferDescriptor::default());
        let mut baked2 = cb2.take_finished().unwrap().into_baked_commands();
        assert_eq!(baked2.encoder.list.len(), 1);
        {
            let snatch_guard = device.snatchable_lock.read();
            let mut trackers = device.trackers.lock();
            baked2
                .initialize_buffer_memory(&mut trackers, &snatch_guard)
                .unwrap();
            let discards = baked2
                .initialize_texture_memory(&mut trackers, &device, &snatch_guard)
                .unwrap();
            assert!(discards.is_empty());
            CommandEncoder::skip_barriers_from_device_tracker(
                &mut trackers,
                &baked2.trackers,
                &snatch_guard,
            );
            assert!(
                !baked2.encoder.is_open,
                "already-initialized resources must not open empty Transit encoder"
            );
            assert_eq!(baked2.encoder.list.len(), 1);
        }

        // 3. Render pass clearing a texture: pre-pass transition encoder, Transit, and Finalize
        //    are all skipped while the texture tracker is still updated to PRESENT.
        let tex = device.create_texture(&wgt::TextureDescriptor {
            label: Some(Cow::Borrowed("color")),
            size: wgt::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgt::TextureDimension::D2,
            format: wgt::TextureFormat::Rgba8Unorm,
            usage: wgt::TextureUsages::RENDER_ATTACHMENT,
            view_formats: Vec::new(),
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&TextureViewDescriptor::default());

        let enc3 = device.create_command_encoder(&wgt::CommandEncoderDescriptor::default());
        {
            let mut pass = enc3.begin_render_pass(ResolvedRenderPassDescriptor {
                label: None,
                color_attachments: Cow::Borrowed(&[Some(RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    load_op: wgt::LoadOp::Clear(wgt::Color::BLACK),
                    store_op: wgt::StoreOp::Store,
                })]),
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.end();
        }
        let cb3 = enc3.finish(&wgt::CommandBufferDescriptor::default());
        let mut baked3 = cb3.take_finished().unwrap().into_baked_commands();
        assert_eq!(
            baked3.encoder.list.len(),
            1,
            "pre-pass render transition encoder should be skipped"
        );
        {
            let texture_tracker_size = device.tracker_indices.textures.size();
            let snatch_guard = device.snatchable_lock.read();
            let mut trackers = device.trackers.lock();
            baked3
                .initialize_buffer_memory(&mut trackers, &snatch_guard)
                .unwrap();
            let discards = baked3
                .initialize_texture_memory(&mut trackers, &device, &snatch_guard)
                .unwrap();
            assert!(discards.is_empty());
            CommandEncoder::skip_barriers_from_device_tracker(
                &mut trackers,
                &baked3.trackers,
                &snatch_guard,
            );
            assert!(!baked3.encoder.is_open);
            assert_eq!(baked3.encoder.list.len(), 1);

            // Simulate Finalize surface transition to PRESENT without opening an encoder.
            let mut used_surface_textures = track::TextureUsageScope::default();
            used_surface_textures.set_size(texture_tracker_size);
            unsafe {
                used_surface_textures
                    .merge_single(&tex, None, wgt::TextureUses::PRESENT)
                    .unwrap();
            }
            trackers
                .textures
                .set_from_usage_scope_and_drain_transitions(&used_surface_textures, &snatch_guard)
                .for_each(drop);
            assert!(!baked3.encoder.is_open);
            assert_eq!(baked3.encoder.list.len(), 1);

            // Verify tracker state was updated to PRESENT without opening Finalize.
            let next_transitions: Vec<_> = trackers
                .textures
                .set_single(&tex, tex.full_range.clone(), wgt::TextureUses::COLOR_TARGET)
                .collect();
            assert_eq!(next_transitions.len(), 1);
            assert_eq!(next_transitions[0].usage.from, wgt::TextureUses::PRESENT);
            assert_eq!(next_transitions[0].usage.to, wgt::TextureUses::COLOR_TARGET);
        }

        // End-to-end submit on the noop queue succeeds cleanly.
        let enc4 = device.create_command_encoder(&wgt::CommandEncoderDescriptor::default());
        let cb4 = enc4.finish(&wgt::CommandBufferDescriptor::default());
        queue.submit(&[cb4]).unwrap();
    }

    #[test]
    fn skip_empty_pending_writes_transit_encoder_on_no_op_transitions() {
        let (device, queue) = create_noop_device_and_queue();

        let dst = device.create_buffer(&wgt::BufferDescriptor {
            label: Some(Cow::Borrowed("dst")),
            size: 16,
            usage: wgt::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        queue.write_buffer(dst, 0, &[1, 2, 3, 4]);

        let encoder = {
            let snatch_guard = device.snatchable_lock.read();
            let mut pending_writes = queue.pending_writes.lock();
            pending_writes
                .pre_submit(&device.command_allocator, &device, &queue, &snatch_guard)
                .unwrap()
                .expect("write_buffer should produce a PendingWrites encoder")
        };

        assert_eq!(
            encoder.inner.list.len(),
            1,
            "PendingWrites Transit encoder should be skipped when HAL transitions are no-ops"
        );
        assert!(
            !encoder.temp_resources.is_empty(),
            "staging buffer must still be retained in temp_resources"
        );
    }
}
