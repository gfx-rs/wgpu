//! Lowering for SPIR-V `OpCopyLogical` (SPIR-V 1.4+).
//!
//! `OpCopyLogical` copies composite values whose SPIR-V types have distinct IDs
//! (for example, explicit- vs. implicit-layout arrays or structs). In Naga IR,
//! distinct member offsets or array strides produce distinct [`Handle<Type>`](crate::Type)
//! entries in [`UniqueArena`], so structs are rebuilt with
//! [`Expression::Compose`](crate::Expression::Compose) and constant-sized arrays
//! lower to bounded [`Statement::Loop`](crate::Statement::Loop) element copies.

use alloc::vec::Vec;

use super::{BlockContext, Error};
use crate::{proc::Emitter, Handle, UniqueArena};

/// Module-wide `(source, target)` expansion budget across `OpCopyLogical` ops,
/// preventing exponential `Compose` unrolling on diamond struct graphs.
const MAX_LOGICAL_COPY_NODES: usize = 65_536;
/// Maximum `source != target` composite nesting depth unrolled by `OpCopyLogical`.
const MAX_LOGICAL_COPY_DEPTH: usize = 64;

/// Module-wide traversal budget, array-containment table, and scratch stack for
/// `OpCopyLogical`.
pub(super) struct LogicalCopyState {
    budget: usize,
    has_array: Vec<bool>,
    pending: Vec<(Handle<crate::Type>, Handle<crate::Type>, usize)>,
}

impl LogicalCopyState {
    pub(super) const fn new() -> Self {
        Self {
            budget: MAX_LOGICAL_COPY_NODES,
            has_array: Vec::new(),
            pending: Vec::new(),
        }
    }

    /// Return `true` when `root` is or transitively contains a [`crate::TypeInner::Array`].
    ///
    /// Element and member types are always inserted into `types` before `parse_type_array`
    /// and `parse_type_struct` insert their enclosing composite (matching
    /// [`crate::proc::Layouter::update`]), so a single forward pass populates
    /// `self.has_array` in topological order.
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

    fn validate_copy_inner(
        &mut self,
        types: &UniqueArena<crate::Type>,
        pending: &mut Vec<(Handle<crate::Type>, Handle<crate::Type>, usize)>,
    ) -> Result<(), Error> {
        while let Some((src, dst, depth)) = pending.pop() {
            if src == dst {
                continue;
            }
            match (&types[src].inner, &types[dst].inner) {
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
                    if depth == MAX_LOGICAL_COPY_DEPTH || count > self.budget {
                        return Err(Error::UnsupportedType(dst));
                    }
                    self.budget -= count;
                    pending.extend(
                        src_members
                            .iter()
                            .zip(dst_members)
                            .map(|(s, d)| (s.ty, d.ty, depth + 1)),
                    );
                }
                (
                    &crate::TypeInner::Array {
                        base: src_base,
                        size: crate::ArraySize::Constant(src_size),
                        ..
                    },
                    &crate::TypeInner::Array {
                        base: dst_base,
                        size: crate::ArraySize::Constant(dst_size),
                        ..
                    },
                ) if src_size == dst_size => {
                    if depth == MAX_LOGICAL_COPY_DEPTH || self.budget == 0 {
                        return Err(Error::UnsupportedType(dst));
                    }
                    self.budget -= 1;
                    pending.push((src_base, dst_base, depth + 1));
                }
                _ => return Err(Error::InvalidOperand),
            }
        }
        Ok(())
    }

    /// Validate that `(source, target)` is a compatible, bounded composite copy before
    /// lowering in [`BlockContext::copy_logical`].
    pub(super) fn validate_copy(
        &mut self,
        types: &UniqueArena<crate::Type>,
        source: Handle<crate::Type>,
        target: Handle<crate::Type>,
    ) -> Result<(), Error> {
        if source == target {
            return if matches!(
                types[source].inner,
                crate::TypeInner::Struct { .. }
                    | crate::TypeInner::Array {
                        size: crate::ArraySize::Constant(_),
                        ..
                    }
            ) {
                Ok(())
            } else {
                Err(Error::InvalidOperand)
            };
        }
        if self.budget == 0 {
            return Err(Error::UnsupportedType(target));
        }
        self.budget -= 1;

        let mut pending = core::mem::take(&mut self.pending);
        pending.push((source, target, 0));
        let result = self.validate_copy_inner(types, &mut pending);
        pending.clear();
        self.pending = pending;
        result
    }
}

#[derive(Clone, Copy)]
enum CopyShape {
    Struct {
        len: usize,
    },
    Array {
        source_base: Handle<crate::Type>,
        target_base: Handle<crate::Type>,
        length: core::num::NonZeroU32,
    },
}

impl BlockContext<'_> {
    fn copy_shape(&self, source: Handle<crate::Type>, target: Handle<crate::Type>) -> CopyShape {
        match (
            &self.module.types[source].inner,
            &self.module.types[target].inner,
        ) {
            (
                &crate::TypeInner::Struct {
                    members: ref src_members,
                    ..
                },
                &crate::TypeInner::Struct {
                    members: ref dst_members,
                    ..
                },
            ) => {
                debug_assert_eq!(src_members.len(), dst_members.len());
                CopyShape::Struct {
                    len: src_members.len(),
                }
            }
            (
                &crate::TypeInner::Array {
                    base: source_base,
                    size: crate::ArraySize::Constant(source_length),
                    ..
                },
                &crate::TypeInner::Array {
                    base: target_base,
                    size: crate::ArraySize::Constant(target_length),
                    ..
                },
            ) => {
                debug_assert_eq!(source_length, target_length);
                CopyShape::Array {
                    source_base,
                    target_base,
                    length: source_length,
                }
            }
            _ => unreachable!("validated by LogicalCopyState::validate_copy"),
        }
    }

    fn struct_member_pair(
        &self,
        source: Handle<crate::Type>,
        target: Handle<crate::Type>,
        index: usize,
    ) -> (Handle<crate::Type>, Handle<crate::Type>) {
        // Re-index `self.module.types` per member so `self` is not borrowed across
        // recursive calls that may insert `u32` into `UniqueArena<Type>`.
        match (
            &self.module.types[source].inner,
            &self.module.types[target].inner,
        ) {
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
            _ => unreachable!("CopyShape::Struct implies Struct inner types"),
        }
    }

    /// Return a cached `LocalVariable` pointer expression of array type `ty`.
    ///
    /// Keying solely by `Handle<Type>` is sound because `copy_logical` handles
    /// `source == target` upfront, `copy_logical_ptr` only recurses into
    /// `copy_logical` on array-free elements (`!has_array`), and `emitter.finish`
    /// flushes pending reads before an earlier sibling array field of the same
    /// type is overwritten.
    fn array_local(
        &mut self,
        ty: Handle<crate::Type>,
        span: crate::Span,
    ) -> Handle<crate::Expression> {
        *self.logical_copy_array_locals.entry(ty).or_insert_with(|| {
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
        })
    }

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
    ) -> Handle<crate::Expression> {
        if source == target {
            return value;
        }
        match self.copy_shape(source, target) {
            CopyShape::Struct { len } => {
                let mut components = Vec::with_capacity(len);
                for index in 0..len {
                    let (source_ty, target_ty) = self.struct_member_pair(source, target, index);
                    let member = self.expressions.append(
                        crate::Expression::AccessIndex {
                            base: value,
                            index: index as u32,
                        },
                        span,
                    );
                    components.push(
                        self.copy_logical(
                            state, source_ty, target_ty, member, emitter, block, span,
                        ),
                    );
                }
                self.expressions.append(
                    crate::Expression::Compose {
                        ty: target,
                        components,
                    },
                    span,
                )
            }
            CopyShape::Array {
                source_base,
                target_base,
                length,
            } => {
                // Flush pending expressions before appending `LocalVariable` and `Literal`
                // expressions (which must stay outside `Statement::Emit`), and before
                // reusing cached array locals across sequential `OpCopyLogical` ops or
                // earlier sibling array fields of the same type.
                block.extend(emitter.finish(self.expressions));
                let source_pointer = self.array_local(source, span);
                let target_pointer = self.array_local(target, span);
                block.push(
                    crate::Statement::Store {
                        pointer: source_pointer,
                        value,
                    },
                    span,
                );
                self.copy_logical_array_loop(
                    state,
                    source_base,
                    target_base,
                    length,
                    source_pointer,
                    target_pointer,
                    block,
                    span,
                    0,
                );
                emitter.start(self.expressions);
                self.expressions.append(
                    crate::Expression::Load {
                        pointer: target_pointer,
                    },
                    span,
                )
            }
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn copy_logical_array_loop(
        &mut self,
        state: &mut LogicalCopyState,
        source_base: Handle<crate::Type>,
        target_base: Handle<crate::Type>,
        source_length: core::num::NonZeroU32,
        src_array_ptr: Handle<crate::Expression>,
        dst_array_ptr: Handle<crate::Expression>,
        block: &mut crate::Block,
        span: crate::Span,
        array_depth: usize,
    ) {
        let index_pointer = if let Some(&ptr) = self.logical_copy_index_locals.get(array_depth) {
            ptr
        } else {
            debug_assert_eq!(self.logical_copy_index_locals.len(), array_depth);
            let u32_ty = self.module.types.insert(
                crate::Type {
                    name: None,
                    inner: crate::TypeInner::Scalar(crate::Scalar::U32),
                },
                crate::Span::UNDEFINED,
            );
            let variable = self.local_arena.append(
                crate::LocalVariable {
                    name: None,
                    ty: u32_ty,
                    init: None,
                },
                span,
            );
            let ptr = self
                .expressions
                .append(crate::Expression::LocalVariable(variable), span);
            self.logical_copy_index_locals.push(ptr);
            ptr
        };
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
        let mut accept = crate::Block::new();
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
        self.copy_logical_ptr(
            state,
            source_base,
            target_base,
            src_elem_ptr,
            dst_elem_ptr,
            &mut loop_emitter,
            &mut body,
            span,
            array_depth + 1,
        );
        body.extend(loop_emitter.finish(self.expressions));

        let mut continuing = crate::Block::new();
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
    }

    #[expect(clippy::too_many_arguments)]
    fn copy_logical_ptr(
        &mut self,
        state: &mut LogicalCopyState,
        source: Handle<crate::Type>,
        target: Handle<crate::Type>,
        src_ptr: Handle<crate::Expression>,
        dst_ptr: Handle<crate::Expression>,
        emitter: &mut Emitter,
        block: &mut crate::Block,
        span: crate::Span,
        array_depth: usize,
    ) {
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
            return;
        }
        match self.copy_shape(source, target) {
            CopyShape::Array {
                source_base,
                target_base,
                length,
            } => {
                block.extend(emitter.finish(self.expressions));
                self.copy_logical_array_loop(
                    state,
                    source_base,
                    target_base,
                    length,
                    src_ptr,
                    dst_ptr,
                    block,
                    span,
                    array_depth,
                );
                emitter.start(self.expressions);
            }
            CopyShape::Struct { len } => {
                let has_array = state.composite_has_array(&self.module.types, source);
                debug_assert_eq!(
                    has_array,
                    state.composite_has_array(&self.module.types, target)
                );
                // Array-free structs can be loaded, rebuilt in SSA via `Compose`, and stored
                // as a whole instead of scalarizing into per-field pointer stores.
                if !has_array {
                    let loaded = self
                        .expressions
                        .append(crate::Expression::Load { pointer: src_ptr }, span);
                    let converted =
                        self.copy_logical(state, source, target, loaded, emitter, block, span);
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
                    for index in 0..len {
                        let (source_ty, target_ty) = self.struct_member_pair(source, target, index);
                        let src_member = self.expressions.append(
                            crate::Expression::AccessIndex {
                                base: src_ptr,
                                index: index as u32,
                            },
                            span,
                        );
                        let dst_member = self.expressions.append(
                            crate::Expression::AccessIndex {
                                base: dst_ptr,
                                index: index as u32,
                            },
                            span,
                        );
                        self.copy_logical_ptr(
                            state,
                            source_ty,
                            target_ty,
                            src_member,
                            dst_member,
                            emitter,
                            block,
                            span,
                            array_depth,
                        );
                    }
                }
            }
        }
    }
}
