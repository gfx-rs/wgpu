//! Lowering for SPIR-V `OpCopyLogical` (SPIR-V 1.4+).
//!
//! `OpCopyLogical` copies aggregate values whose SPIR-V types have distinct IDs
//! (for example, explicit- vs. implicit-layout arrays or structs). In Naga IR,
//! distinct member offsets or array strides produce distinct [`Handle<Type>`](crate::Type)
//! entries in [`UniqueArena`], so structs and short arrays of array-free elements are
//! rebuilt with [`Expression::Compose`](crate::Expression::Compose), while longer
//! constant-sized arrays lower to bounded [`Statement::Loop`](crate::Statement::Loop)
//! element copies.

use alloc::vec::Vec;

use super::{BlockContext, Error};
use crate::{proc::Emitter, Handle, UniqueArena};

/// Module-wide `(source, target)` expansion budget across `OpCopyLogical` ops,
/// preventing exponential `Compose` unrolling on diamond struct graphs.
const MAX_LOGICAL_COPY_NODES: usize = 65_536;
/// Maximum `source != target` composite nesting depth lowered by `OpCopyLogical`.
const MAX_LOGICAL_COPY_DEPTH: usize = 64;
/// Maximum nested `source != target` array loop depth emitted by `OpCopyLogical`,
/// keeping recursive `Validator::validate_block_impl` frames within a 1 MiB stack.
const MAX_LOGICAL_COPY_ARRAY_DEPTH: usize = 16;
/// Constant-sized arrays of at most this many array-free elements are unrolled like
/// structs instead of being copied through local variables and a loop.
const MAX_UNROLLED_ARRAY_LEN: u32 = 8;

/// Module-wide traversal budget and array-containment table for `OpCopyLogical`.
pub(super) struct LogicalCopyState {
    budget: usize,
    has_array: Vec<bool>,
}

impl LogicalCopyState {
    pub(super) const fn new() -> Self {
        Self {
            budget: MAX_LOGICAL_COPY_NODES,
            has_array: Vec::new(),
        }
    }

    /// Return `true` when `root` is or transitively contains a [`crate::TypeInner::Array`].
    ///
    /// Results are memoized per handle because a plain recursive walk is exponential on
    /// diamond struct graphs. A forward scan suffices: a [`UniqueArena`] handle exists only
    /// after insertion, so struct members always precede their struct (as
    /// [`crate::proc::Layouter::update`] also assumes), and an out-of-order member would
    /// panic on the index below rather than be misclassified. `types` only grows while
    /// functions are parsed; `process_entry_point`'s `types.replace` runs afterwards and
    /// only rewrites member bindings.
    fn composite_has_array(
        &mut self,
        types: &UniqueArena<crate::Type>,
        root: Handle<crate::Type>,
    ) -> bool {
        let start = self.has_array.len();
        if start < types.len() {
            self.has_array.reserve(types.len() - start);
            for (_, ty) in types.iter().skip(start) {
                let contains_array = match ty.inner {
                    crate::TypeInner::Array { .. } => true,
                    crate::TypeInner::Struct { ref members, .. } => {
                        members.iter().any(|m| self.has_array[m.ty.index()])
                    }
                    _ => false,
                };
                self.has_array.push(contains_array);
            }
        }
        self.has_array[root.index()]
    }
}

impl BlockContext<'_> {
    #[expect(clippy::too_many_arguments)]
    pub(super) fn copy_logical(
        &mut self,
        state: &mut LogicalCopyState,
        source: Handle<crate::Type>,
        target: Handle<crate::Type>,
        value: Handle<crate::Expression>,
        emitter: &mut Emitter,
        block: &mut crate::Block,
        span: crate::Span,
    ) -> Result<Handle<crate::Expression>, Error> {
        let mut lowerer = LogicalCopyLowerer {
            types: &mut self.module.types,
            local_arena: self.local_arena,
            expressions: self.expressions,
            state,
            span,
        };
        lowerer.copy_value(source, target, value, 0, emitter, block)
    }
}

struct LogicalCopyLowerer<'a> {
    types: &'a mut UniqueArena<crate::Type>,
    local_arena: &'a mut crate::Arena<crate::LocalVariable>,
    expressions: &'a mut crate::Arena<crate::Expression>,
    state: &'a mut LogicalCopyState,
    span: crate::Span,
}

impl LogicalCopyLowerer<'_> {
    fn struct_member_pair(
        &self,
        source: Handle<crate::Type>,
        target: Handle<crate::Type>,
        index: usize,
    ) -> (Handle<crate::Type>, Handle<crate::Type>) {
        match (&self.types[source].inner, &self.types[target].inner) {
            (
                &crate::TypeInner::Struct {
                    members: ref src_members,
                    ..
                },
                &crate::TypeInner::Struct {
                    members: ref dst_members,
                    ..
                },
            ) => (src_members[index].ty, dst_members[index].ty),
            _ => unreachable!(),
        }
    }

    fn new_local(&mut self, ty: Handle<crate::Type>) -> Handle<crate::Expression> {
        let span = self.span;
        let variable = self.local_arena.append(
            crate::LocalVariable {
                name: None,
                ty,
                init: None,
            },
            span,
        );
        self.expressions
            .append(crate::Expression::LocalVariable(variable), span)
    }

    fn copy_value(
        &mut self,
        source: Handle<crate::Type>,
        target: Handle<crate::Type>,
        value: Handle<crate::Expression>,
        depth: usize,
        emitter: &mut Emitter,
        block: &mut crate::Block,
    ) -> Result<Handle<crate::Expression>, Error> {
        if source == target {
            return Ok(value);
        }
        let span = self.span;
        match (&self.types[source].inner, &self.types[target].inner) {
            (
                &crate::TypeInner::Struct {
                    members: ref src_members,
                    ..
                },
                &crate::TypeInner::Struct {
                    members: ref dst_members,
                    ..
                },
            ) if src_members.len() == dst_members.len() => {
                let count = src_members.len();
                let cost = count.max(1);
                if depth == MAX_LOGICAL_COPY_DEPTH || cost > self.state.budget {
                    return Err(Error::UnsupportedType(target));
                }
                self.state.budget -= cost;
                let mut components = Vec::with_capacity(count);
                for index in 0..count {
                    let (src_member_ty, dst_member_ty) =
                        self.struct_member_pair(source, target, index);
                    let member = self.expressions.append(
                        crate::Expression::AccessIndex {
                            base: value,
                            index: index as u32,
                        },
                        span,
                    );
                    components.push(self.copy_value(
                        src_member_ty,
                        dst_member_ty,
                        member,
                        depth + 1,
                        emitter,
                        block,
                    )?);
                }
                Ok(self.expressions.append(
                    crate::Expression::Compose {
                        ty: target,
                        components,
                    },
                    span,
                ))
            }
            (
                &crate::TypeInner::Array {
                    base: source_base,
                    size: crate::ArraySize::Constant(length),
                    ..
                },
                &crate::TypeInner::Array {
                    base: target_base,
                    size: crate::ArraySize::Constant(target_length),
                    ..
                },
            ) if length == target_length => {
                if length.get() <= MAX_UNROLLED_ARRAY_LEN
                    && !self.state.composite_has_array(self.types, source_base)
                {
                    let count = length.get() as usize;
                    if depth == MAX_LOGICAL_COPY_DEPTH || count > self.state.budget {
                        return Err(Error::UnsupportedType(target));
                    }
                    self.state.budget -= count;
                    let mut components = Vec::with_capacity(count);
                    for index in 0..length.get() {
                        let element = self
                            .expressions
                            .append(crate::Expression::AccessIndex { base: value, index }, span);
                        components.push(self.copy_value(
                            source_base,
                            target_base,
                            element,
                            depth + 1,
                            emitter,
                            block,
                        )?);
                    }
                    return Ok(self.expressions.append(
                        crate::Expression::Compose {
                            ty: target,
                            components,
                        },
                        span,
                    ));
                }
                if depth == MAX_LOGICAL_COPY_DEPTH || self.state.budget == 0 {
                    return Err(Error::UnsupportedType(target));
                }
                self.state.budget -= 1;
                // Flush pending expressions before appending `LocalVariable` and `Literal`
                // expressions (which must stay outside `Statement::Emit`).
                block.extend(emitter.finish(self.expressions));
                let source_pointer = self.new_local(source);
                let target_pointer = self.new_local(target);
                block.push(
                    crate::Statement::Store {
                        pointer: source_pointer,
                        value,
                    },
                    span,
                );
                self.copy_array_loop(
                    source_base,
                    target_base,
                    length,
                    source_pointer,
                    target_pointer,
                    depth + 1,
                    1,
                    block,
                )?;
                emitter.start(self.expressions);
                Ok(self.expressions.append(
                    crate::Expression::Load {
                        pointer: target_pointer,
                    },
                    span,
                ))
            }
            _ => Err(Error::InvalidOperand),
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn copy_array_loop(
        &mut self,
        source_base: Handle<crate::Type>,
        target_base: Handle<crate::Type>,
        source_length: core::num::NonZeroU32,
        src_array_ptr: Handle<crate::Expression>,
        dst_array_ptr: Handle<crate::Expression>,
        depth: usize,
        array_depth: usize,
        block: &mut crate::Block,
    ) -> Result<(), Error> {
        let span = self.span;
        let u32_ty = self.types.insert(
            crate::Type {
                name: None,
                inner: crate::TypeInner::Scalar(crate::Scalar::U32),
            },
            crate::Span::UNDEFINED,
        );
        let index_pointer = self.new_local(u32_ty);
        let zero = self
            .expressions
            .append(crate::Expression::Literal(crate::Literal::U32(0)), span);
        let one = self
            .expressions
            .append(crate::Expression::Literal(crate::Literal::U32(1)), span);
        let length = self.expressions.append(
            crate::Expression::Literal(crate::Literal::U32(source_length.get())),
            span,
        );
        block.push(
            crate::Statement::Store {
                pointer: index_pointer,
                value: zero,
            },
            span,
        );

        let mut body = crate::Block::new();
        let mut loop_emitter = Emitter::default();
        loop_emitter.start(self.expressions);
        let index = self.expressions.append(
            crate::Expression::Load {
                pointer: index_pointer,
            },
            span,
        );
        let condition = self.expressions.append(
            crate::Expression::Binary {
                op: crate::BinaryOperator::GreaterEqual,
                left: index,
                right: length,
            },
            span,
        );
        body.extend(loop_emitter.finish(self.expressions));
        let mut accept = crate::Block::with_capacity(1);
        accept.push(crate::Statement::Break, span);
        body.push(
            crate::Statement::If {
                condition,
                accept,
                reject: crate::Block::new(),
            },
            span,
        );
        loop_emitter.start(self.expressions);
        let src_elem_ptr = self.expressions.append(
            crate::Expression::Access {
                base: src_array_ptr,
                index,
            },
            span,
        );
        let dst_elem_ptr = self.expressions.append(
            crate::Expression::Access {
                base: dst_array_ptr,
                index,
            },
            span,
        );
        self.copy_ptr(
            source_base,
            target_base,
            src_elem_ptr,
            dst_elem_ptr,
            depth,
            array_depth,
            &mut loop_emitter,
            &mut body,
        )?;
        body.extend(loop_emitter.finish(self.expressions));

        let mut continuing = crate::Block::with_capacity(2);
        loop_emitter.start(self.expressions);
        let index = self.expressions.append(
            crate::Expression::Load {
                pointer: index_pointer,
            },
            span,
        );
        let next = self.expressions.append(
            crate::Expression::Binary {
                op: crate::BinaryOperator::Add,
                left: index,
                right: one,
            },
            span,
        );
        continuing.extend(loop_emitter.finish(self.expressions));
        continuing.push(
            crate::Statement::Store {
                pointer: index_pointer,
                value: next,
            },
            span,
        );
        block.push(
            crate::Statement::Loop {
                body,
                continuing,
                break_if: None,
            },
            span,
        );
        Ok(())
    }

    /// Pointer-to-pointer counterpart of [`Self::copy_value`] used inside array loops, so
    /// nested arrays and array-containing struct fields are copied in place instead of
    /// being loaded into and stored back from extra local variables on every iteration.
    #[expect(clippy::too_many_arguments)]
    fn copy_ptr(
        &mut self,
        source: Handle<crate::Type>,
        target: Handle<crate::Type>,
        src_ptr: Handle<crate::Expression>,
        dst_ptr: Handle<crate::Expression>,
        depth: usize,
        array_depth: usize,
        emitter: &mut Emitter,
        block: &mut crate::Block,
    ) -> Result<(), Error> {
        let span = self.span;
        if source == target {
            let loaded = self
                .expressions
                .append(crate::Expression::Load { pointer: src_ptr }, span);
            block.extend(emitter.finish(self.expressions));
            block.push(
                crate::Statement::Store {
                    pointer: dst_ptr,
                    value: loaded,
                },
                span,
            );
            emitter.start(self.expressions);
            return Ok(());
        }
        match (&self.types[source].inner, &self.types[target].inner) {
            (
                &crate::TypeInner::Array {
                    base: source_base,
                    size: crate::ArraySize::Constant(length),
                    ..
                },
                &crate::TypeInner::Array {
                    base: target_base,
                    size: crate::ArraySize::Constant(target_length),
                    ..
                },
            ) if length == target_length => {
                if depth == MAX_LOGICAL_COPY_DEPTH
                    || array_depth == MAX_LOGICAL_COPY_ARRAY_DEPTH
                    || self.state.budget == 0
                {
                    return Err(Error::UnsupportedType(target));
                }
                self.state.budget -= 1;
                block.extend(emitter.finish(self.expressions));
                self.copy_array_loop(
                    source_base,
                    target_base,
                    length,
                    src_ptr,
                    dst_ptr,
                    depth + 1,
                    array_depth + 1,
                    block,
                )?;
                emitter.start(self.expressions);
                Ok(())
            }
            (
                &crate::TypeInner::Struct {
                    members: ref src_members,
                    ..
                },
                &crate::TypeInner::Struct {
                    members: ref dst_members,
                    ..
                },
            ) if src_members.len() == dst_members.len() => {
                // Array-free structs can be loaded, rebuilt in SSA via `Compose`, and stored
                // as a whole instead of scalarizing into per-field pointer stores (`copy_value`
                // checks `depth` and charges `count.max(1)` against `self.state.budget`). Because
                // `source` contains no `Array`, `copy_value` cannot reach its `(Array, Array)`
                // arm (which starts loops at `array_depth = 1`) even if `target` does, so
                // `MAX_LOGICAL_COPY_ARRAY_DEPTH` cannot be reset from inside `copy_ptr`.
                if !self.state.composite_has_array(self.types, source) {
                    let loaded = self
                        .expressions
                        .append(crate::Expression::Load { pointer: src_ptr }, span);
                    let converted =
                        self.copy_value(source, target, loaded, depth, emitter, block)?;
                    block.extend(emitter.finish(self.expressions));
                    block.push(
                        crate::Statement::Store {
                            pointer: dst_ptr,
                            value: converted,
                        },
                        span,
                    );
                    emitter.start(self.expressions);
                } else {
                    let count = src_members.len();
                    if depth == MAX_LOGICAL_COPY_DEPTH || count > self.state.budget {
                        return Err(Error::UnsupportedType(target));
                    }
                    self.state.budget -= count;
                    for index in 0..count {
                        let (src_member_ty, dst_member_ty) =
                            self.struct_member_pair(source, target, index);
                        let src_field = self.expressions.append(
                            crate::Expression::AccessIndex {
                                base: src_ptr,
                                index: index as u32,
                            },
                            span,
                        );
                        let dst_field = self.expressions.append(
                            crate::Expression::AccessIndex {
                                base: dst_ptr,
                                index: index as u32,
                            },
                            span,
                        );
                        self.copy_ptr(
                            src_member_ty,
                            dst_member_ty,
                            src_field,
                            dst_field,
                            depth + 1,
                            array_depth,
                            emitter,
                            block,
                        )?;
                    }
                }
                Ok(())
            }
            _ => Err(Error::InvalidOperand),
        }
    }
}
