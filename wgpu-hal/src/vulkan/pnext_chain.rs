use core::ffi::c_void;

use ash::vk;

/// A caller-provided `pNext` chain.
///
/// Like any raw pointer, constructing a `PnextChain` is safe, but using it
/// is probably not.
#[derive(Debug)]
pub struct PnextChain(*mut vk::BaseOutStructure<'static>);

// SAFETY: The pointer is only dereferenced at the Vulkan call that consumes
// the chain. The contract for methods consuming a `PnextChain` require that
// it remain valid and unaliased.
unsafe impl Send for PnextChain {}
unsafe impl Sync for PnextChain {}

impl PnextChain {
    /// Wraps a raw chain pointer that conveys Vulkan extensions.
    ///
    /// This method is safe, but methods that actually operate on or consume a
    /// [`PnextChain`] are probably not.
    pub fn new(chain: *mut c_void) -> Self {
        Self(chain.cast())
    }

    /// Splices this chain in front of `existing`, the current `p_next` of a
    /// Vulkan info struct, and returns the new chain head.
    ///
    /// # Safety
    ///
    /// The chain must still be valid, and the info struct must be passed to the
    /// Vulkan call that consumes the chain.
    pub(crate) unsafe fn splice_into(self, existing: *const c_void) -> *const c_void {
        unsafe {
            let mut tail = self.0;
            while !(*tail).p_next.is_null() {
                tail = (*tail).p_next;
            }
            (*tail).p_next = existing.cast_mut().cast();
        }
        self.0.cast()
    }
}
