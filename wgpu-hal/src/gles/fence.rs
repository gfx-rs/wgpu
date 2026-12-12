use alloc::{sync::Arc, vec::Vec};
use core::sync::atomic::Ordering;
use std::time::Instant;
use wgpu_sync::RwLock;

use glow::HasContext;

use crate::AtomicFenceValue;

/// Longest time `wait` holds the context lock in one `glClientWaitSync` call. Shorter slices
/// let other threads take the context sooner but cost more lock cycles and wakeups. Some
/// drivers sleep about 1.6 ms for any shorter timeout, so going below 1 ms gains little.
const WAIT_SLICE_NS: u32 = 1_000_000;

#[derive(Debug)]
struct GLFence {
    // Since a fence can be `Copy`ed, there can exist some
    // cases where a fence could be destroyed while something
    // else is still using it. Therefore, while a function is
    // using this fence (and doesn't keep pending read locked),
    // it should clone the `Arc` to show it needs this to
    // stay alive.
    //
    // The arc should not be kept after a function has finished
    sync: Arc<glow::Fence>,
    value: crate::FenceValue,
}

#[derive(Debug)]
pub struct Fence {
    last_completed: AtomicFenceValue,
    pending: RwLock<Vec<GLFence>>,
    fence_behavior: wgt::GlFenceBehavior,
}

impl crate::DynFence for Fence {}

#[cfg(send_sync)]
unsafe impl Send for Fence {}
#[cfg(send_sync)]
unsafe impl Sync for Fence {}

impl Fence {
    pub fn new(options: &wgt::GlBackendOptions) -> Self {
        Self {
            last_completed: AtomicFenceValue::new(0),
            pending: RwLock::new(Vec::new()),
            fence_behavior: options.fence_behavior,
        }
    }

    pub fn signal(
        &self,
        gl: &glow::Context,
        value: crate::FenceValue,
    ) -> Result<(), crate::DeviceError> {
        if self.fence_behavior.is_auto_finish() {
            self.last_completed.store(value, Ordering::Release);
            return Ok(());
        }

        let sync = unsafe { gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0) }
            .map_err(|_| crate::DeviceError::OutOfMemory)?;
        self.pending.write().push(GLFence {
            sync: Arc::new(sync),
            value,
        });

        Ok(())
    }

    pub fn satisfied(&self, value: crate::FenceValue) -> bool {
        self.last_completed.load(Ordering::Acquire) >= value
    }

    pub fn get_latest(&self, gl: &glow::Context) -> crate::FenceValue {
        let mut max_value = self.last_completed.load(Ordering::Acquire);

        if self.fence_behavior.is_auto_finish() {
            return max_value;
        }

        let pending = self.pending.read();

        for gl_fence in pending.iter() {
            if gl_fence.value <= max_value {
                // We already know this was good, no need to check again
                continue;
            }
            // We have pending `read` locked, so we shouldn't have to clone it.
            let status = unsafe { gl.get_sync_status(*gl_fence.sync) };
            if status == glow::SIGNALED {
                max_value = gl_fence.value;
            } else {
                // Anything after the first unsignalled is guaranteed to also be unsignalled
                break;
            }
        }

        // Track the latest value, to save ourselves some querying later
        self.last_completed.fetch_max(max_value, Ordering::AcqRel);

        max_value
    }

    pub fn maintain(&self, gl: &glow::Context) {
        if self.fence_behavior.is_auto_finish() {
            return;
        }

        let latest = self.get_latest(gl);
        let mut pending = self.pending.write();
        pending.retain_mut(|gl_fence| {
            if gl_fence.value > latest {
                true
            } else if let Some(fence) = Arc::get_mut(&mut gl_fence.sync) {
                unsafe {
                    gl.delete_sync(*fence);
                }
                false
            } else {
                // Another function is currently using this value. In general, these should finish
                // very quickly (for wait because the fence should already be signaled, an all
                // others are just fast), but submit should be very fast, so we shouldn't block on
                // this.
                true
            }
        });
    }

    /// Takes the context lock itself, so the caller must not hold it.
    pub fn wait(
        &self,
        context: &super::AdapterContext,
        wait_value: crate::FenceValue,
        timeout: Option<core::time::Duration>,
    ) -> Result<bool, crate::DeviceError> {
        let last_completed = self.last_completed.load(Ordering::Acquire);

        if self.fence_behavior.is_auto_finish() {
            return Ok(last_completed >= wait_value);
        }

        // We already know this fence has been signalled to that value. Return signalled.
        if last_completed >= wait_value {
            return Ok(true);
        }

        let pending = self.pending.read();

        // Find a matching fence
        let gl_fence = pending.iter().find(|gl_fence| gl_fence.value >= wait_value);

        let Some(gl_fence) = gl_fence else {
            log::warn!("Tried to wait for {wait_value} but that value has not been signalled yet");
            return Ok(false);
        };

        // clone to show we're using the fence
        let sync = gl_fence.sync.clone();
        let fence_value = gl_fence.value;

        drop(pending);

        // MAX_CLIENT_WAIT_TIMEOUT_WEBGL is:
        // - 1s in Gecko https://searchfox.org/mozilla-central/rev/754074e05178e017ef6c3d8e30428ffa8f1b794d/dom/canvas/WebGLTypes.h#1386
        // - 0 in WebKit https://github.com/WebKit/WebKit/blob/4ef90d4672ca50267c0971b85db403d9684508ea/Source/WebCore/html/canvas/WebGL2RenderingContext.cpp#L110
        // - 0 in Chromium https://source.chromium.org/chromium/chromium/src/+/main:third_party/blink/renderer/modules/webgl/webgl2_rendering_context_base.cc;l=112;drc=a3cb0ac4c71ec04abfeaed199e5d63230eca2551
        let timeout_ns = if cfg!(any(webgl, Emscripten)) {
            0
        } else {
            timeout
                .map(|t| t.as_nanos().min(u32::MAX as u128) as u32)
                .unwrap_or(u32::MAX)
        };

        let timeout_ns = timeout_ns.min(i32::MAX as u32);
        // Instant::now would panic on wasm32-unknown-unknown, but the timeout is 0 so this skips.
        let start = (timeout_ns > WAIT_SLICE_NS).then(Instant::now);
        let status = loop {
            let remaining_ns = start.map_or(timeout_ns, |start| {
                timeout_ns.saturating_sub(start.elapsed().as_nanos().min(u32::MAX as u128) as u32)
            });
            let slice_ns = remaining_ns.min(WAIT_SLICE_NS);
            let status = unsafe {
                context.lock().client_wait_sync(
                    *sync,
                    glow::SYNC_FLUSH_COMMANDS_BIT,
                    slice_ns as i32,
                )
            };
            if status != glow::TIMEOUT_EXPIRED || slice_ns == remaining_ns {
                break status;
            }
        };

        drop(sync);

        let signalled = match status {
            glow::ALREADY_SIGNALED | glow::CONDITION_SATISFIED => true,
            glow::TIMEOUT_EXPIRED | glow::WAIT_FAILED => false,
            _ => {
                log::warn!("Unexpected result from client_wait_sync: {status}");
                false
            }
        };

        if signalled {
            self.last_completed.fetch_max(fence_value, Ordering::AcqRel);
        }

        Ok(signalled)
    }

    pub fn destroy(self, gl: &glow::Context) {
        if self.fence_behavior.is_auto_finish() {
            return;
        }

        for gl_fence in self.pending.into_inner() {
            unsafe {
                gl.delete_sync(
                    Arc::into_inner(gl_fence.sync)
                        .expect("A function has failed to drop all its references to this"),
                );
            }
        }
    }
}
