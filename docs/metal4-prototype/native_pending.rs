//! Thread-bound ownership of asynchronous native submissions.
use std::{any::Any, cell::RefCell};
struct Pending {
    work: Option<metal_rust::metal4::SubmittedCommandBuffers>,
    _resources: Box<dyn Any>,
}
impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(work) = self.work.take() {
            let _ = work.wait();
        }
    }
}
thread_local! {
    static PENDING: RefCell<Vec<Pending>> = const { RefCell::new(Vec::new()) };
}
pub(crate) fn enable(queue: &wgpu::Queue) -> Result<(), String> {
    let hal =
        unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }.ok_or("Metal queue unavailable")?;
    hal.enable_strict_event_sync().map_err(|e| format!("{e:?}"))
}
pub(crate) fn retain(work: metal_rust::metal4::SubmittedCommandBuffers, resources: impl Any) {
    PENDING.with(|pending| {
        let mut pending = pending.borrow_mut();
        pending.retain(|p| {
            !p.work
                .as_ref()
                .is_some_and(|w| w.is_complete().unwrap_or(false))
        });
        pending.push(Pending {
            work: Some(work),
            _resources: Box::new(resources),
        });
    });
}
pub(crate) fn gate(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    event: metal_rust::metal::SharedEvent,
) -> Result<(), String> {
    let command = device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Native Metal completion gate"),
        })
        .finish();
    // SAFETY: all callers use the native device backing this exact queue; strict
    // event synchronization is enabled before encoding this command buffer.
    unsafe { crate::interpolation::ConsumerWait::new(event).submit(queue, vec![command]) }?;
    Ok(())
}
