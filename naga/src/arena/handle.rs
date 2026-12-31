//! Well-typed indices into [`Arena`]s and [`UniqueArena`]s.
//!
//! This module defines [`Handle`] and related types.
//!
//! [`Arena`]: super::Arena
//! [`UniqueArena`]: super::UniqueArena

use core::{cmp::Ordering, fmt, hash, marker::PhantomData};

/// An unique index in the arena array that a handle points to.
/// The "non-max" part ensures that an `Option<Handle<T>>` has
/// the same size and representation as `Handle<T>`.
pub type Index = crate::non_max_u32::NonMaxU32;

#[derive(Clone, Copy, Debug, thiserror::Error, PartialEq)]
#[error("Handle {index} of {kind} is either not present, or inaccessible yet")]
pub struct BadHandle {
    pub kind: &'static str,
    pub index: usize,
}

impl BadHandle {
    pub fn new<T>(handle: Handle<T>) -> Self {
        Self {
            kind: core::any::type_name::<T>(),
            index: handle.index(),
        }
    }
}

/// A strongly typed reference to an arena item.
///
/// A `Handle` value can be used as an index into an [`Arena`] or [`UniqueArena`].
///
/// [`Arena`]: super::Arena
/// [`UniqueArena`]: super::UniqueArena
#[cfg_attr(feature = "serialize", derive(serde::Serialize))]
#[cfg_attr(feature = "deserialize", derive(serde::Deserialize))]
#[cfg_attr(
    any(feature = "serialize", feature = "deserialize"),
    serde(transparent)
)]
#[cfg_attr(feature = "arbitrary", derive(arbitrary::Arbitrary))]
pub struct Handle<T> {
    index: Index,
    #[cfg_attr(any(feature = "serialize", feature = "deserialize"), serde(skip))]
    marker: PhantomData<T>,
}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Handle<T> {}

impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index
    }
}

impl<T> Eq for Handle<T> {}

impl<T> PartialOrd for Handle<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for Handle<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.index.cmp(&other.index)
    }
}

impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        write!(formatter, "[{}]", self.index)
    }
}

impl<T> hash::Hash for Handle<T> {
    fn hash<H: hash::Hasher>(&self, hasher: &mut H) {
        self.index.hash(hasher)
    }
}

impl<T> Handle<T> {
    pub(crate) const fn new(index: Index) -> Self {
        Handle {
            index,
            marker: PhantomData,
        }
    }

    /// Returns the index of this handle.
    pub const fn index(self) -> usize {
        self.index.get() as usize
    }

    /// Convert a `usize` index into a `Handle<T>`.
    ///
    /// # Warning
    ///
    /// **Strongly avoid using this function unless you have no other option.**
    ///
    /// [`Handle<T>`] exists to keep arena indices strongly typed and prevent
    /// mixing up unrelated indices. Constructing a handle from a raw `usize`
    /// bypasses that guarantee completely: this function only checks that
    /// `index` is representable as an `Index`, not that it refers to a real
    /// or intended entry.
    ///
    /// Misusing this function can cause:
    ///
    /// - **Silent logic bugs**: an index from the wrong arena (for example,
    ///   another [`Module`](crate::Module) or [`Function`](crate::Function)),
    ///   or from an unrelated `usize`, can silently refer to a completely
    ///   different item of type `T`.
    /// - **Validation failures or panics**: an out-of-range or not-yet-valid
    ///   index will trigger a `BadHandle` error or panic when indexing an
    ///   [`Arena`](super::Arena) or [`UniqueArena`](super::UniqueArena).
    /// - **Hard-to-debug breakage**: even if you only round-trip a handle from
    ///   [`Handle::index`], losing the `Handle<T>` type makes it much harder to
    ///   verify that the handle stays paired with its originating arena and is
    ///   not invalidated by compaction or rewriting.
    ///
    /// Always prefer passing and storing [`Handle<T>`] values directly.
    ///
    /// # Panics
    ///
    /// Panics if `index` does not fit in `u32` or equals [`u32::MAX`].
    pub fn from_usize(index: usize) -> Self {
        let handle_index = u32::try_from(index)
            .ok()
            .and_then(Index::new)
            .expect("Handle index overflows");
        Handle::new(handle_index)
    }

    /// Write this handle's index to `formatter`, preceded by `prefix`.
    pub fn write_prefixed(
        &self,
        formatter: &mut fmt::Formatter,
        prefix: &'static str,
    ) -> fmt::Result {
        formatter.write_str(prefix)?;
        <usize as fmt::Display>::fmt(&self.index(), formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_usize_roundtrip() {
        let handle = Handle::<()>::from_usize(0);
        assert_eq!(handle.index(), 0);

        let handle = Handle::<()>::from_usize(42);
        assert_eq!(handle.index(), 42);

        let max_valid = (u32::MAX - 1) as usize;
        let handle = Handle::<()>::from_usize(max_valid);
        assert_eq!(handle.index(), max_valid);
    }

    #[test]
    #[should_panic(expected = "Handle index overflows")]
    fn from_usize_overflow_u32_max() {
        let _ = Handle::<()>::from_usize(u32::MAX as usize);
    }

    #[test]
    #[should_panic(expected = "Handle index overflows")]
    fn from_usize_overflow_usize_max() {
        let _ = Handle::<()>::from_usize(usize::MAX);
    }
}
