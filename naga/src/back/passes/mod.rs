/*!
IR passes that backends run on a module before writing it.

Each backend calls `run` on the module it is given, a [`Cow`] the caller may
pass borrowed or owned, and the module's [`ModuleInfo`]. The caller decides
which entry points the module contains, must replace its overrides with
constants first, for example with
[`process_overrides`](crate::back::pipeline_constants::process_overrides), and
must have validated it.

A pass that changes a borrowed module works on a copy; an owned module is
changed in place. A pass may leave unused items, forward references among a
function's expressions, and calls to functions that come later in the arena:
if any pass changed the module, the runner compacts it, which removes the
unused items and puts the rest in order, then validates it again and returns
the new info. If no pass changed the module, the runner returns the module and
info it was given. With [`PassOptions::compact`], the runner always compacts,
and removes everything the entry points don't use.

The passes are:

- Uniform matrix layout, selected by `Passes::uniform_matrix_layout`: gives
  `var<uniform>` globals types that have std140-compatible layouts. Matrices
  whose columns std140 would pad but WGSL does not (`matCx2<f32>` and
  `matCx{2,3,4}<f16>`) are stored as column vectors: a struct member matrix
  becomes one member per column of the containing struct, and any other
  matrix becomes a struct of its columns. The pass rewrites the accesses and
  loads that use them. A dynamic column index into such a matrix indexes the
  loaded matrix, so it is bounds-checked under the `index` policy, not the
  `buffer` policy.
- Immediate words, selected by `Passes::immediate_words`: gives `var<immediate>`
  globals that contain 16-bit scalars a struct of `u32` words as their type,
  so that the target needs no 16-bit immediate storage. The pass rewrites
  their loads to assemble the value from the words.
*/
#![cfg_attr(
    not(any(glsl_out, hlsl_out, msl_out, spv_out)),
    allow(
        dead_code,
        reason = "shared helpers can be dead if none of the enabled backends need it"
    )
)]

mod emit;
mod immediate_words;
mod uniform_matrix_layout;

pub use immediate_words::ImmediateWordsError;
pub use uniform_matrix_layout::UniformMatrixLayoutError;

use alloc::{borrow::Cow, boxed::Box};

use crate::{
    compact::{try_compact, Dropped, KeepUnused, ReorderError},
    valid::{Capabilities, ModuleInfo, ValidationError, ValidationFlags, Validator},
    Module, WithSpan,
};

/// An error produced while running the passes a backend requested.
#[derive(Clone, Debug, thiserror::Error)]
pub enum PassError {
    #[error(transparent)]
    Reorder(#[from] ReorderError),
    #[error("module failed revalidation after backend passes")]
    Validation(#[from] Box<WithSpan<ValidationError>>),
    #[error(transparent)]
    UniformMatrixLayout(#[from] UniformMatrixLayoutError),
    #[error(transparent)]
    ImmediateWords(#[from] ImmediateWordsError),
}

/// Options for the IR passes a backend runs before writing a module.
///
/// The SPIR-V, HLSL, MSL and GLSL backends' `Options` each hold one.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize))]
#[cfg_attr(feature = "deserialize", derive(serde::Deserialize))]
#[cfg_attr(feature = "deserialize", serde(default))]
pub struct PassOptions {
    /// After the passes, remove everything the module's entry points don't
    /// use, so the output doesn't depend on what unused items the module had.
    ///
    /// If `false`, the module is compacted only if a pass changed it, and then
    /// unused items the caller left in are kept.
    pub compact: bool,
}

/// The passes a backend requests.
#[derive(Clone, Debug, Default)]
pub(crate) struct Passes {
    /// See [`PassOptions::compact`].
    pub compact: bool,
    /// Give `var<uniform>` globals std140-compatible types.
    pub uniform_matrix_layout: bool,
    /// Store `var<immediate>` globals that contain 16-bit scalars as 32-bit
    /// words.
    pub immediate_words: bool,
}

impl From<PassOptions> for Passes {
    fn from(options: PassOptions) -> Self {
        let PassOptions { compact } = options;
        Self {
            compact,
            ..Self::default()
        }
    }
}

/// Run `passes` on `module`, whose validation results are `info`.
///
/// Return the module the backend should write and its [`ModuleInfo`], which
/// are `module` and `info` themselves if no pass changed anything.
pub(crate) fn run<'a>(
    module: Cow<'a, Module>,
    info: &'a ModuleInfo,
    passes: &Passes,
) -> Result<(Cow<'a, Module>, Cow<'a, ModuleInfo>), PassError> {
    let Passes {
        compact,
        uniform_matrix_layout,
        immediate_words,
    } = *passes;
    // Each pass calls `Cow::to_mut` only if it will change the module, which
    // copies a borrowed module and is free for an owned one, reports whether
    // it changed it, and adds what it left for compaction to remove to
    // `dropped`.
    let mut module = module;
    let mut changed = false;
    let dropped = Dropped::default();
    if uniform_matrix_layout {
        changed |= uniform_matrix_layout::run(&mut module)?;
    }
    if immediate_words {
        changed |= immediate_words::run(&mut module)?;
    }
    finish(module, info, changed, compact, &dropped)
}

/// Compact `module` if a pass `changed` it or `compact` is set, and validate
/// it again. Otherwise return `module` and `info` unchanged.
///
/// Compaction removes the items in `dropped`, and with `compact` everything
/// else unused too. Named expressions count as used, so a pass that leaves an
/// expression unused should not name it. Forward references must follow the
/// rule described in [`ReorderError`].
fn finish<'a>(
    mut module: Cow<'a, Module>,
    info: &'a ModuleInfo,
    changed: bool,
    compact: bool,
    dropped: &Dropped,
) -> Result<(Cow<'a, Module>, Cow<'a, ModuleInfo>), PassError> {
    if compact {
        try_compact(module.to_mut(), KeepUnused::No, dropped)?;
    } else if changed {
        // The caller chose what the module contains, so keep what's unused.
        try_compact(module.to_mut(), KeepUnused::Yes, dropped)?;
    } else {
        return Ok((module, Cow::Borrowed(info)));
    }
    let info = Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module)?;
    Ok((module, Cow::Owned(info)))
}
