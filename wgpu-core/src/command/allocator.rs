use alloc::{boxed::Box, vec::Vec};

use crate::lock::{rank, Mutex};

/// A pool of free [`wgpu_hal::CommandEncoder`]s, owned by a `Device`.
///
/// Each encoder in this list is in the "closed" state.
///
/// Since a raw [`CommandEncoder`][ce] is itself a pool for allocating
/// raw [`CommandBuffer`][cb]s, this is a pool of pools.
///
/// [`wgpu_hal::CommandEncoder`]: hal::CommandEncoder
/// [ce]: hal::CommandEncoder
/// [cb]: hal::Api::CommandBuffer
pub(crate) struct CommandAllocator {
    free_encoders: Mutex<Vec<Box<dyn hal::DynCommandEncoder>>>,
}

impl CommandAllocator {
    pub(crate) fn new() -> Self {
        Self {
            free_encoders: Mutex::new(rank::COMMAND_ALLOCATOR_FREE_ENCODERS, Vec::new()),
        }
    }

    /// Return a fresh [`wgpu_hal::CommandEncoder`] in the "closed" state.
    ///
    /// If we have free encoders in the pool, take one of those. Otherwise,
    /// create a new one on `device`.
    ///
    /// [`wgpu_hal::CommandEncoder`]: hal::CommandEncoder
    pub(crate) fn acquire_encoder(
        &self,
        device: &dyn hal::DynDevice,
        queue: &dyn hal::DynQueue,
    ) -> Result<Box<dyn hal::DynCommandEncoder>, hal::DeviceError> {
        let mut free_encoders = self.free_encoders.lock();
        match free_encoders.pop() {
            Some(encoder) => Ok(encoder),
            None => unsafe {
                let hal_desc = hal::CommandEncoderDescriptor { label: None, queue };
                device.create_command_encoder(&hal_desc)
            },
        }
    }

    /// Add `encoder` back to the free pool.
    pub(crate) fn release_encoder(&self, encoder: Box<dyn hal::DynCommandEncoder>) {
        let mut free_encoders = self.free_encoders.lock();
        free_encoders.push(encoder);
    }
}

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;

    use crate::{instance::InstanceBuilder, resource::BufferDescriptor};

    /// Pending writes can grow an encoder's memory far beyond what other uses need.
    #[test]
    fn pending_writes_encoders_are_not_shared() {
        let mut builder = InstanceBuilder::new(
            "test",
            wgt::InstanceDescriptor {
                backends: wgt::Backends::NOOP,
                flags: wgt::InstanceFlags::empty(),
                backend_options: wgt::BackendOptions {
                    noop: wgt::NoopBackendOptions::enabled(),
                    ..Default::default()
                },
                ..wgt::InstanceDescriptor::new_without_display_handle()
            },
            None,
        );
        builder.try_add_hal(hal::api::Noop);
        let adapter = builder
            .build()
            .request_adapter(&Default::default(), wgt::Backends::NOOP)
            .unwrap();
        let (device, queue) = adapter.request_device(&Default::default()).unwrap();

        let buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: 4,
            usage: wgt::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(Arc::clone(&buffer), 0, &[0; 4]);
        queue.submit(&[]);
        device.poll(wgt::PollType::wait_indefinitely()).unwrap();

        assert!(device.command_allocator.free_encoders.lock().is_empty());
    }
}
