/*!
IR passes that backends run on a module before writing it.

Each backend calls `run` on the module it is given, a [`Cow`] the caller may
pass borrowed or owned, and the module's [`ModuleInfo`]. The caller decides
which entry points the module contains, must replace its overrides with
constants first, for example with
[`process_overrides`](crate::back::pipeline_constants::process_overrides)
(except for the WGSL backend, which writes overrides), and must have validated
it.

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
    not(any(glsl_out, hlsl_out, msl_out, spv_out, wgsl_out)),
    allow(
        dead_code,
        reason = "shared helpers can be dead if none of the enabled backends need it"
    )
)]

mod emit;
mod immediate_words;
mod loop_bounding;
mod uniform_matrix_layout;
pub mod workgroup_zero_init;

pub use immediate_words::ImmediateWordsError;
pub use uniform_matrix_layout::UniformMatrixLayoutError;

use alloc::{borrow::Cow, boxed::Box};

use crate::{
    compact::{try_compact, Dropped, KeepUnused, ReorderError},
    inline::InlineStrategy,
    valid::{Capabilities, ModuleInfo, ValidationError, ValidationFlags, Validator},
    Module, WithSpan,
};

/// An error produced while running the passes a backend requested.
#[derive(Clone, Debug, thiserror::Error)]
pub enum PassError {
    #[error(transparent)]
    Reorder(#[from] ReorderError),
    #[error(transparent)]
    WorkgroupZeroInit(#[from] workgroup_zero_init::WorkgroupZeroInitError),
    #[error("module failed revalidation after backend passes")]
    Validation(#[from] Box<WithSpan<ValidationError>>),
    #[error(transparent)]
    UniformMatrixLayout(#[from] UniformMatrixLayoutError),
    #[error(transparent)]
    ImmediateWords(#[from] ImmediateWordsError),
}

/// Options for the IR passes a backend runs before writing a module.
///
/// The SPIR-V, HLSL, MSL, GLSL and WGSL backends' `Options` each hold one.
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
#[derive(Clone, Debug)]
pub(crate) struct Passes {
    /// See [`PassOptions::compact`].
    pub compact: bool,
    /// Which calls to inline. This runs before and after the other passes.
    pub inline: InlineStrategy,
    /// Run [`loop_bounding`].
    pub loop_bounding: bool,
    /// Give `var<uniform>` globals std140-compatible types.
    pub uniform_matrix_layout: bool,
    /// Store `var<immediate>` globals that contain 16-bit scalars as 32-bit
    /// words.
    pub immediate_words: bool,
    /// Run [`workgroup_zero_init`].
    pub workgroup_zero_init: bool,
}

/// The passes for `options`, with every other pass off. Backends turn on the
/// passes they need with struct update syntax.
impl From<PassOptions> for Passes {
    fn from(options: PassOptions) -> Self {
        let PassOptions { compact } = options;
        Self {
            compact,
            inline: InlineStrategy::Never,
            loop_bounding: false,
            uniform_matrix_layout: false,
            immediate_words: false,
            workgroup_zero_init: false,
        }
    }
}

/// Run `passes` on `module`, whose validation results are `info`.
///
/// Return the module the backend should write and its [`ModuleInfo`], which
/// are `module` and `info` themselves if no pass changed anything.
pub(crate) fn run<'a>(
    mut module: Cow<'a, Module>,
    info: &'a ModuleInfo,
    passes: &Passes,
) -> Result<(Cow<'a, Module>, Cow<'a, ModuleInfo>), PassError> {
    let Passes {
        compact,
        inline,
        loop_bounding,
        uniform_matrix_layout,
        immediate_words,
        workgroup_zero_init,
    } = *passes;
    // TESTING ONLY: inline every call whenever the backend inlines at all.
    let inline = match inline {
        InlineStrategy::Never => InlineStrategy::Never,
        _ => InlineStrategy::All,
    };
    // Each pass calls `Cow::to_mut` only if it will change the module, which
    // copies a borrowed module and is free for an owned one, reports whether
    // it changed it, and adds what it left for compaction to remove to
    // `dropped`.
    let mut changed = false;
    let mut dropped = Dropped::default();
    // Inline first, so the other passes never see calls the backend can't
    // express, such as `uniform` pointer arguments, which the uniform layout
    // pass doesn't rewrite.
    let (inlined_changed, inlined) = crate::inline::inline_in_place(&mut module, inline);
    changed |= inlined_changed;
    dropped.functions = inlined;
    // Loop bounding runs before any pass that writes loops of its own, so
    // those loops aren't bounded.
    if loop_bounding {
        changed |= loop_bounding::run(&mut module);
    }
    if uniform_matrix_layout {
        changed |= uniform_matrix_layout::run(&mut module)?;
    }
    if immediate_words {
        changed |= immediate_words::run(&mut module)?;
    }
    // Zero-init only adds a prologue to entry points, so it needs nothing
    // from the passes above and changes nothing they depend on.
    if workgroup_zero_init {
        changed |= workgroup_zero_init::run(&mut module)?;
    }
    // Inline again: the passes above may have added functions, such as the
    // uniform layout pass's converters, that a backend inlining every call
    // can't write. The bodies it copies were bounded already, and loops the
    // passes wrote stay unbounded.
    let (inlined_changed, inlined) = crate::inline::inline_in_place(&mut module, inline);
    changed |= inlined_changed;
    dropped.functions.insert_iter(inlined.iter());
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

/// Parse and validate `source`, run `pass` on it, and then compact and
/// validate the result as [`run`] does.
///
/// Return `None` if the pass reported that it left the module unchanged, in
/// which case it must not have copied it either.
#[cfg(all(test, feature = "wgsl-in"))]
pub(crate) fn run_pass_on_wgsl<E>(
    source: &str,
    pass: impl FnOnce(&mut Cow<'_, Module>) -> Result<bool, E>,
) -> Result<Option<Module>, PassError>
where
    PassError: From<E>,
{
    let module = crate::front::wgsl::parse_str(source).unwrap();
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap();
    let mut prepared = Cow::Borrowed(&module);
    let changed = pass(&mut prepared)?;
    if !changed {
        assert!(
            matches!(prepared, Cow::Borrowed(_)),
            "unchanged module was copied"
        );
        return Ok(None);
    }
    let (prepared, _) = finish(prepared, &info, changed, false, &Dropped::default())?;
    Ok(Some(prepared.into_owned()))
}
