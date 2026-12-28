use alloc::{format, vec::Vec};

use spirv::Word;

use super::{
    block::{DebugInfoInner, DebugInfoMode, NonSemanticDebugInfo},
    helpers::map_storage_class,
    Block, Instruction, Writer, WriterFlags, BITS_PER_BYTE,
};
use crate::{
    arena::Handle,
    back::spv::BlockContext,
    proc::{Alignment, TypeResolution},
};

/// Base type encodings used by [`Instruction::debug_type_basic`], not present in the spirv library
/// <https://github.khronos.org/SPIRV-Registry/nonsemantic/NonSemantic.Shader.DebugInfo.html#BaseTypeAttributeEncoding>
#[allow(unused, reason = "naga doesnt expose all scalar types")]
enum DebugBaseTypeEncodings {
    Unspecified = 0,
    Address = 1,
    Boolean = 2,
    Float = 3,
    Signed = 4,
    SignedChar = 5,
    Unsigned = 6,
    UnsignedChar = 7,
}

impl From<crate::Scalar> for DebugBaseTypeEncodings {
    fn from(scalar: crate::Scalar) -> Self {
        match scalar.kind {
            crate::ScalarKind::Bool => Self::Boolean,
            crate::ScalarKind::Float => Self::Float,
            crate::ScalarKind::Sint => Self::Signed,
            crate::ScalarKind::Uint => Self::Unsigned,
            crate::ScalarKind::AbstractInt | crate::ScalarKind::AbstractFloat => Self::Unspecified,
        }
    }
}

/// Composite type encodings, used by [`Instruction::debug_type_composite`], not present in the spirv library
/// <https://github.khronos.org/SPIRV-Registry/nonsemantic/NonSemantic.Shader.DebugInfo.html#CompositeTypes>
#[allow(unused, reason = "naga unions")]
enum DebugCompositeTypes {
    Class = 0,
    Structure = 1,
    Union = 2,
}

bitflags::bitflags! {
    /// Debug info flags, not present in the spirv library
    /// <https://github.khronos.org/SPIRV-Registry/nonsemantic/NonSemantic.Shader.DebugInfo.html#DebugFlags>
    struct DebugInfoFlags: u32 {
        const IS_PROTECTED = 1 << 0;
        const IS_PRIVATE = 1 << 1;
        const IS_PUBLIC = 1 << 0 | 1 << 1;
        const IS_LOCAL = 1 << 2;
        const IS_DEFINITION = 1 << 3;
        const FWD_DECL = 1 << 4;
        const ARTIFICIAL = 1 << 5;
        const EXPLICIT = 1 << 6;
        const PROTOTYPED = 1 << 7;
        const OBJECT_POINTER = 1 << 8;
        const STATIC_MEMBER = 1 << 9;
        const INDIRECT_VARIABLE = 1 << 10;
        const L_VALUE_REFERENCE = 1 << 11;
        const R_VALUE_REFERENCE = 1 << 12;
        const IS_OPTIMIZED = 1 << 13;
        const IS_ENUM_CLASS = 1 << 14;
        const TYPE_PASS_BY_VALUE = 1 << 15;
        const TYPE_PASS_BY_REFERENCE = 1 << 16;
        const UNKNOWN_PHYSICAL_LAYOUT = 1 << 17;
    }
}

// Eq is fine because line/src/column are interned
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DebugSourceLocationData {
    pub source: Word,
    pub line: Word,
    pub column: Word,
}

impl BlockContext<'_> {
    pub(super) fn push_debug_scope(&mut self, block: &mut Block) {
        self.debug_last_line = None;
        let Some(debug_info) = self.debug_info else {
            return;
        };

        let DebugInfoMode::NonSemantic(ref non_semantic) = debug_info.mode else {
            return;
        };

        let Some(scope_id) = self.debug_scope_id.or(self.debug_function_id) else {
            return;
        };

        block
            .body
            .push(self.writer.debug_scope_instruction(non_semantic, scope_id));
    }

    pub(super) fn emit_lexical_block_debug_info(
        &mut self,
        debug_info: Option<&DebugInfoInner>,
        span: crate::Span,
    ) {
        let Some(debug_info) = debug_info else {
            return;
        };
        let DebugInfoMode::NonSemantic(ref non_semantic) = debug_info.mode else {
            return;
        };

        let parent = self
            .debug_scope_id
            .or(self.debug_function_id)
            .unwrap_or(non_semantic.debug_info_none_id);

        let source_loc = self
            .writer
            .make_debug_sourceloc(debug_info, non_semantic, span);

        let id = self.gen_id();
        Instruction::debug_lexical_block(
            non_semantic.ext_inst_id,
            self.writer.void_type,
            id,
            source_loc,
            parent,
            None,
        )
        .to_words(&mut self.writer.logical_layout.debug_declarations);

        self.debug_scope_id = Some(id);
    }

    pub(super) fn emit_named_expression_debug(
        &mut self,
        expr_handle: Handle<crate::Expression>,
        block: &mut Block,
    ) {
        let Some(debug_info) = self.debug_info else {
            return;
        };
        let DebugInfoMode::NonSemantic(ref non_semantic) = debug_info.mode else {
            return;
        };

        let Some(name) = self.ir_function.named_expressions.get(&expr_handle) else {
            return;
        };

        if self.debug_named_expression_ids.contains(&expr_handle) {
            return;
        }

        if matches!(
            self.ir_function.expressions[expr_handle],
            crate::Expression::FunctionArgument(_)
        ) {
            return;
        }

        let Some(debug_function_id) = self.debug_function_id else {
            return;
        };

        let span = self.ir_function.expressions.get_span(expr_handle);

        let value_id = self.cached[expr_handle];
        let name_id = self.writer.make_debug_string(Some(name), debug_info);
        let type_id = self.writer.get_debug_type(
            self.ir_module,
            debug_info,
            &self.fun_info[expr_handle].ty,
            span,
        );
        let source_loc = self
            .writer
            .make_debug_sourceloc(debug_info, non_semantic, span);

        let parent = self.debug_scope_id.unwrap_or(debug_function_id);
        let zero_id = self.writer.make_debug_flags(DebugInfoFlags::empty());

        let local_variable_id = self.writer.id_gen.next();
        Instruction::debug_local_variable(
            non_semantic.ext_inst_id,
            self.writer.void_type,
            local_variable_id,
            name_id,
            type_id,
            source_loc,
            parent,
            zero_id,
            None,
        )
        .to_words(&mut self.writer.logical_layout.debug_declarations);

        let debug_value_id = self.writer.id_gen.next();
        block.body.push(Instruction::debug_value(
            non_semantic.ext_inst_id,
            self.writer.void_type,
            debug_value_id,
            local_variable_id,
            value_id,
            non_semantic.empty_debug_expression_id,
            &[],
        ));

        self.debug_named_expression_ids.insert(expr_handle);
    }

    pub(super) fn emit_debug_line(
        &mut self,
        block: &mut Block,
        debug_info: Option<&DebugInfoInner>,
        span: crate::Span,
    ) {
        let Some(debug_info) = debug_info else {
            return;
        };

        match debug_info.mode {
            DebugInfoMode::NonSemantic(ref non_semantic) => {
                if span.is_defined() {
                    let location = self
                        .writer
                        .make_debug_sourceloc(debug_info, non_semantic, span);

                    if self.debug_last_line == Some(location) {
                        return;
                    }

                    self.debug_last_line = Some(location);

                    let instruction = self.writer.debug_line_instruction(non_semantic, location);
                    block.body.push(instruction);
                } else if self.debug_last_line.take().is_some() {
                    let instruction = self.writer.debug_no_line_instruction(non_semantic);
                    block.body.push(instruction);
                }
            }
            DebugInfoMode::Line { source_file_id } => {
                let loc: crate::SourceLocation = span.location(debug_info.source_code);
                block.body.push(Instruction::line(
                    source_file_id,
                    loc.line_number,
                    loc.line_position,
                ));
            }
        }
    }
}

impl Writer {
    fn make_debug_sourceloc(
        &mut self,
        debug_info: &DebugInfoInner,
        non_semantic: &NonSemanticDebugInfo,
        span: crate::Span,
    ) -> DebugSourceLocationData {
        let (line, column) = if span.is_defined() {
            let location = span.location(debug_info.source_code);
            (location.line_number, location.line_position)
        } else {
            (0, 0)
        };

        let line_id = self.get_constant_scalar(crate::Literal::U32(line));
        let column_id = self.get_constant_scalar(crate::Literal::U32(column));

        DebugSourceLocationData {
            source: non_semantic.debug_source_id,
            line: line_id,
            column: column_id,
        }
    }

    fn make_debug_string(&mut self, text: Option<&str>, debug_info: &DebugInfoInner) -> Word {
        match (text, &debug_info.mode) {
            (Some(text), _) if !text.is_empty() => {
                let id = self.id_gen.next();
                self.debug_strings.push(Instruction::string(text, id));
                id
            }
            (_, &DebugInfoMode::NonSemantic(ref non_semantic)) => non_semantic.empty_string_id,
            (_, &DebugInfoMode::Line { .. }) => 0,
        }
    }

    fn make_debug_flags(&mut self, flags: DebugInfoFlags) -> Word {
        self.get_constant_scalar(crate::Literal::U32(flags.bits()))
    }

    fn debug_scope_instruction(
        &mut self,
        non_semantic: &NonSemanticDebugInfo,
        debug_scope_id: Word,
    ) -> Instruction {
        let id = self.id_gen.next();
        Instruction::debug_scope(
            non_semantic.ext_inst_id,
            self.void_type,
            id,
            debug_scope_id,
            None,
        )
    }

    fn debug_line_instruction(
        &mut self,
        non_semantic: &NonSemanticDebugInfo,
        location: DebugSourceLocationData,
    ) -> Instruction {
        // emitting multiline spans is easy and very doable (by just
        // constructing a span at the span.range().unwrap().end) but
        // we would have to disable that for functions (the whole
        // function would get highlighted before being stepped into)
        // and loops (same thing) and then it gets wonky
        let id = self.id_gen.next();
        Instruction::debug_line(
            non_semantic.ext_inst_id,
            self.void_type,
            id,
            non_semantic.debug_source_id,
            location.line,
            location.line,
            location.column,
            location.column,
        )
    }

    fn debug_no_line_instruction(&mut self, non_semantic: &NonSemanticDebugInfo) -> Instruction {
        let id = self.id_gen.next();
        Instruction::debug_no_line(non_semantic.ext_inst_id, self.void_type, id)
    }

    /// Emits [`Instruction::debug_type_basic`]
    fn emit_debug_type_basic(
        &mut self,
        debug_info: &DebugInfoInner,
        non_semantic: &NonSemanticDebugInfo,
        scalar: crate::Scalar,
    ) -> Word {
        let key = crate::TypeInner::Scalar(scalar);
        if let Some(&id) = self.debug_type_ids.get(&key) {
            return id;
        }

        let name_base = match scalar.kind {
            crate::ScalarKind::Sint => "i",
            crate::ScalarKind::Uint => "u",
            crate::ScalarKind::Float => "f",
            crate::ScalarKind::Bool => "bool",
            // shouldnt reach backend
            crate::ScalarKind::AbstractInt | crate::ScalarKind::AbstractFloat => "?",
        };

        let scalar_name = if scalar.kind == crate::ScalarKind::Bool {
            "bool".into()
        } else {
            let bit_size = scalar.width * BITS_PER_BYTE;
            format!("{name_base}{bit_size}")
        };

        let no_flags_id = self.make_debug_flags(DebugInfoFlags::empty());
        let name_id = self.make_debug_string(Some(&scalar_name), debug_info);
        let size_id = self.get_constant_scalar(crate::Literal::U32(
            scalar.width as u32 * BITS_PER_BYTE as u32,
        ));
        let encoding_id = self.get_constant_scalar(crate::Literal::U32(
            DebugBaseTypeEncodings::from(scalar) as u32,
        ));

        let id = self.id_gen.next();
        Instruction::debug_type_basic(
            non_semantic.ext_inst_id,
            self.void_type,
            id,
            name_id,
            size_id,
            encoding_id,
            no_flags_id,
            None,
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        self.debug_type_ids.insert(key, id);

        id
    }

    /// Emits [`Instruction::debug_type_vector`]
    fn emit_debug_type_vector(
        &mut self,
        debug_info: &DebugInfoInner,
        non_semantic: &NonSemanticDebugInfo,
        scalar: crate::Scalar,
        size: crate::VectorSize,
    ) -> Word {
        let key = crate::TypeInner::Vector { size, scalar };
        if let Some(&id) = self.debug_type_ids.get(&key) {
            return id;
        }

        let base_id = self.emit_debug_type_basic(debug_info, non_semantic, scalar);
        let count_id = self.get_constant_scalar(crate::Literal::U32(u32::from(size)));

        let id = self.id_gen.next();
        Instruction::debug_type_vector(
            non_semantic.ext_inst_id,
            self.void_type,
            id,
            base_id,
            count_id,
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        self.debug_type_ids.insert(key, id);

        id
    }

    /// Emits [`Instruction::debug_type_matrix`]
    fn emit_debug_type_matrix(
        &mut self,
        debug_info: &DebugInfoInner,
        non_semantic: &NonSemanticDebugInfo,
        scalar: crate::Scalar,
        columns: crate::VectorSize,
        rows: crate::VectorSize,
    ) -> Word {
        let key = crate::TypeInner::Matrix {
            columns,
            rows,
            scalar,
        };
        if let Some(&id) = self.debug_type_ids.get(&key) {
            return id;
        }

        let vector_id = self.emit_debug_type_vector(debug_info, non_semantic, scalar, rows);
        let count_id = self.get_constant_scalar(crate::Literal::U32(u32::from(columns)));
        let column_major_id = self.get_constant_scalar(crate::Literal::Bool(true));

        let id = self.id_gen.next();
        Instruction::debug_type_matrix(
            non_semantic.ext_inst_id,
            self.void_type,
            id,
            vector_id,
            count_id,
            column_major_id,
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        self.debug_type_ids.insert(key, id);

        id
    }

    /// Emits [`Instruction::debug_type_array`]
    ///
    /// If size is zero, treated as runtime-sized
    fn emit_debug_type_array(
        &mut self,
        non_semantic: &NonSemanticDebugInfo,
        key: crate::TypeInner,
        base_id: Word,
        count: u32,
    ) -> Word {
        if let Some(&id) = self.debug_type_ids.get(&key) {
            return id;
        }

        let count_id = self.get_constant_scalar(crate::Literal::U32(count));

        let id = self.id_gen.next();
        Instruction::debug_type_array(
            non_semantic.ext_inst_id,
            self.void_type,
            id,
            base_id,
            count_id,
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        self.debug_type_ids.insert(key, id);

        id
    }

    /// Emits [`Instruction::debug_type_pointer`]
    fn emit_debug_type_pointer(
        &mut self,
        non_semantic: &NonSemanticDebugInfo,
        key: crate::TypeInner,
        base_id: Word,
        space: crate::AddressSpace,
    ) -> Word {
        let storage_class = map_storage_class(space) as u32;

        if let Some(&id) = self.debug_type_ids.get(&key) {
            return id;
        }

        let no_flags_id = self.make_debug_flags(DebugInfoFlags::empty());
        let storage_class_id = self.get_constant_scalar(crate::Literal::U32(storage_class));

        let id = self.id_gen.next();
        Instruction::debug_type_pointer(
            non_semantic.ext_inst_id,
            self.void_type,
            id,
            base_id,
            storage_class_id,
            no_flags_id,
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        self.debug_type_ids.insert(key, id);

        id
    }

    /// Emits [`Instruction::debug_type_composite`] +
    /// [`Instruction::debug_type_member`] for every member
    #[expect(clippy::too_many_arguments, reason = "internal helper")]
    fn emit_debug_type_struct(
        &mut self,
        ir_module: &crate::Module,
        debug_info: &DebugInfoInner,
        non_semantic: &NonSemanticDebugInfo,
        name: Option<&str>,
        members: &[crate::StructMember],
        struct_span: u32,
        span: crate::Span,
    ) -> Word {
        /// Calculates the rough size of `TypeInner`. We can afford a non-exact
        /// calculation because we emit with [`DebugInfoFlags::UNKNOWN_PHYSICAL_LAYOUT`].
        fn inexact_type_size(ty: &crate::TypeInner) -> u32 {
            let bytes = match *ty {
                crate::TypeInner::Scalar(scalar) | crate::TypeInner::Atomic(scalar) => {
                    scalar.width as u32
                }
                crate::TypeInner::Vector { size, scalar } => u32::from(size) * scalar.width as u32,
                crate::TypeInner::Matrix {
                    columns,
                    rows,
                    scalar,
                } => Alignment::from(rows) * scalar.width as u32 * u32::from(columns),
                crate::TypeInner::Array { size, stride, .. } => match size {
                    crate::ArraySize::Constant(size) => size.get().saturating_mul(stride),
                    _ => stride,
                },
                crate::TypeInner::Struct { span, .. } => span,
                _ => 1,
            };

            bytes.saturating_mul(BITS_PER_BYTE as u32)
        }

        let location = self.make_debug_sourceloc(debug_info, non_semantic, span);
        let name_id = self.make_debug_string(name, debug_info);
        let tag_id =
            self.get_constant_scalar(crate::Literal::U32(DebugCompositeTypes::Structure as u32));
        let unknown_flags_id = self.make_debug_flags(DebugInfoFlags::UNKNOWN_PHYSICAL_LAYOUT);

        let mut member_ids = Vec::with_capacity(members.len());
        let mut max_member_end = 0u32;

        for member in members {
            let offset_bits = member.offset.saturating_mul(BITS_PER_BYTE as u32);

            // per spec, size has to be greater than zero
            let size_bits =
                inexact_type_size(&ir_module.types[member.ty].inner).max(BITS_PER_BYTE as u32);

            max_member_end = u32::max(max_member_end, offset_bits.saturating_add(size_bits));

            let member_type_id = self.debug_type_id(ir_module, debug_info, member.ty);
            let member_name_id = self.make_debug_string(member.name.as_deref(), debug_info);
            let offset_id = self.get_constant_scalar(crate::Literal::U32(offset_bits));
            let size_id = self.get_constant_scalar(crate::Literal::U32(size_bits));

            let member_id = self.id_gen.next();
            Instruction::debug_type_member(
                non_semantic.ext_inst_id,
                self.void_type,
                member_id,
                member_name_id,
                member_type_id,
                location,
                offset_id,
                size_id,
                unknown_flags_id,
                None,
            )
            .to_words(&mut self.logical_layout.debug_declarations);

            member_ids.push(member_id);
        }

        // per spec, size must be at least as large as the
        // last member + its size; ideally we'd use struct_span
        // here, but since the member size calculations are inexact,
        // we cant trust that to be larger
        let size_id = self.get_constant_scalar(crate::Literal::U32(
            struct_span
                .saturating_mul(BITS_PER_BYTE as u32)
                .max(max_member_end),
        ));

        let id = self.id_gen.next();
        Instruction::debug_type_composite(
            non_semantic.ext_inst_id,
            self.void_type,
            id,
            name_id,
            tag_id,
            location,
            non_semantic.compilation_unit_id,
            non_semantic.empty_string_id,
            size_id,
            unknown_flags_id,
            &member_ids,
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        id
    }

    /// Emits an opaque type's (e.g. image, sampler) debug info
    /// with [`Instruction::debug_type_composite`]
    fn emit_debug_type_opaque(
        &mut self,
        debug_info: &DebugInfoInner,
        non_semantic: &NonSemanticDebugInfo,
        name: Option<&str>,
        span: crate::Span,
    ) -> Word {
        let id = self.id_gen.next();

        // the convention from spirv docs dictates no Members, Size as DebugInfoNone,
        // a mangled name (to avoid clashes);

        let mangled_name = match name.filter(|n| !n.is_empty()) {
            Some(name) => format!("naga_opaque_{name}_{id}"),
            None => format!("naga_opaque_{id}"),
        };

        let location = self.make_debug_sourceloc(debug_info, non_semantic, span);
        let name_id = self.make_debug_string(Some(&mangled_name), debug_info);

        // class and flags are unspecified by the spec for opaque types; slang uses Class and
        // UNKNOWN_PHYSICAL_LAYOUT like we do (makes sense), dxc seems inconsistent
        let tag_id =
            self.get_constant_scalar(crate::Literal::U32(DebugCompositeTypes::Class as u32));
        let unknown_physical_layout_flags_id =
            self.make_debug_flags(DebugInfoFlags::UNKNOWN_PHYSICAL_LAYOUT);

        Instruction::debug_type_composite(
            non_semantic.ext_inst_id,
            self.void_type,
            id,
            name_id,
            tag_id,
            location,
            non_semantic.compilation_unit_id,
            non_semantic.empty_string_id,
            non_semantic.debug_info_none_id,
            unknown_physical_layout_flags_id,
            &[],
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        id
    }

    fn emit_debug_type(
        &mut self,
        ir_module: &crate::Module,
        debug_info: &DebugInfoInner,
        non_semantic: &NonSemanticDebugInfo,
        inner: &crate::TypeInner,
        name: Option<&str>,
        span: crate::Span,
    ) -> Word {
        match *inner {
            crate::TypeInner::Scalar(scalar) | crate::TypeInner::Atomic(scalar) => {
                self.emit_debug_type_basic(
                    debug_info,
                    non_semantic,
                    scalar,
                )
            }
            crate::TypeInner::Vector { size, scalar } => {
                self.emit_debug_type_vector(debug_info, non_semantic, scalar, size)
            }
            crate::TypeInner::Matrix {
                columns,
                rows,
                scalar,
            } => self.emit_debug_type_matrix(debug_info, non_semantic, scalar, columns, rows),
            crate::TypeInner::Array { base, size, .. }
            | crate::TypeInner::BindingArray { base, size } => {
                let base_id = self.debug_type_id(ir_module, debug_info, base);

                // from DebugTypeArray, if zero is provided as the size, the array is
                // treated as runtime-sized (i.e. dynamic); Pending shouldn't reach
                // spv-out (MSL out does the same thing)
                let count = match size {
                    crate::ArraySize::Constant(size) => size.get(),
                    crate::ArraySize::Pending(_) | crate::ArraySize::Dynamic => 0,
                };

                self.emit_debug_type_array(non_semantic, inner.clone(), base_id, count)
            }
            crate::TypeInner::Pointer { base, space } => {
                let base_id = self.debug_type_id(ir_module, debug_info, base);

                self.emit_debug_type_pointer(non_semantic, inner.clone(), base_id, space)
            }
            crate::TypeInner::ValuePointer {
                size,
                scalar,
                space,
            } => {
                let base_id = match size {
                    Some(size) => {
                        self.emit_debug_type_vector(debug_info, non_semantic, scalar, size)
                    }
                    None => self.emit_debug_type_basic(debug_info, non_semantic, scalar),
                };

                self.emit_debug_type_pointer(non_semantic, inner.clone(), base_id, space)
            }
            crate::TypeInner::Struct {
                ref members,
                span: struct_span,
            } => self.emit_debug_type_struct(
                ir_module,
                debug_info,
                non_semantic,
                name,
                members,
                struct_span,
                span,
            ),
            crate::TypeInner::CooperativeMatrix { .. } // supported in version 101
            | crate::TypeInner::Image { .. }
            | crate::TypeInner::Sampler { .. }
            | crate::TypeInner::AccelerationStructure { .. }
            | crate::TypeInner::RayQuery { .. }
            | crate::TypeInner::HitObject => {
                self.emit_debug_type_opaque(debug_info, non_semantic, name, span)
            }
        }
    }

    #[must_use]
    fn get_debug_type(
        &mut self,
        ir_module: &crate::Module,
        debug_info: &DebugInfoInner,
        resolution: &TypeResolution,
        span: crate::Span,
    ) -> Word {
        let DebugInfoMode::NonSemantic(ref non_semantic) = debug_info.mode else {
            return self.void_type;
        };

        match *resolution {
            TypeResolution::Handle(ty) => {
                if let Some(&id) = self.debug_type_handle_ids.get(&ty) {
                    return id;
                }

                let type_data = &ir_module.types[ty];
                let id = self.emit_debug_type(
                    ir_module,
                    debug_info,
                    non_semantic,
                    &type_data.inner,
                    type_data.name.as_deref(),
                    ir_module.types.get_span(ty),
                );

                self.debug_type_handle_ids.insert(ty, id);
                id
            }
            TypeResolution::Value(ref inner) => {
                if let Some(&id) = self.debug_type_ids.get(inner) {
                    return id;
                }

                let id =
                    self.emit_debug_type(ir_module, debug_info, non_semantic, inner, None, span);
                self.debug_type_ids.insert(inner.clone(), id);
                id
            }
        }
    }

    #[must_use]
    pub(super) fn debug_type_id(
        &mut self,
        ir_module: &crate::Module,
        debug_info: &DebugInfoInner,
        ty: Handle<crate::Type>,
    ) -> Word {
        self.get_debug_type(
            ir_module,
            debug_info,
            &TypeResolution::Handle(ty),
            crate::Span::UNDEFINED,
        )
    }

    pub(super) fn emit_debug_info(
        &mut self,
        source_code: &str,
        source_file_id: Word,
        language: spirv::SourceLanguage,
    ) -> Option<NonSemanticDebugInfo> {
        if !self.flags.contains(WriterFlags::DEBUG_INFO_NON_SEMANTIC) {
            return None;
        }

        let ext_inst_id = self.id_gen.next();
        Instruction::ext_inst_import(ext_inst_id, "NonSemantic.Shader.DebugInfo.100")
            .to_words(&mut self.logical_layout.ext_inst_imports);
        if self.physical_layout.version < 0x10600 {
            self.use_extension("SPV_KHR_non_semantic_info");
        }

        let empty_string_id = self.id_gen.next();
        self.debug_strings
            .push(Instruction::string("", empty_string_id));

        let mut source_string_ids = Vec::new();
        let source_chunks = super::helpers::string_to_byte_chunks(source_code, u16::MAX as usize);
        if source_chunks.is_empty() {
            source_string_ids.push(empty_string_id);
        } else {
            for chunk in source_chunks {
                let chunk = core::str::from_utf8(chunk).expect("chunk boundaries preserve UTF-8");
                if chunk.is_empty() {
                    source_string_ids.push(empty_string_id);
                } else {
                    let id = self.id_gen.next();
                    self.debug_strings.push(Instruction::string(chunk, id));
                    source_string_ids.push(id);
                }
            }
        }

        let debug_source_id = self.id_gen.next();
        Instruction::debug_source(
            ext_inst_id,
            self.void_type,
            debug_source_id,
            source_file_id,
            Some(source_string_ids[0]),
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        for &text_id in &source_string_ids[1..] {
            let continued_id = self.id_gen.next();

            Instruction::debug_source_continued(ext_inst_id, self.void_type, continued_id, text_id)
                .to_words(&mut self.logical_layout.debug_declarations);
        }

        let debug_info_none_id = self.id_gen.next();
        Instruction::debug_info_none(ext_inst_id, self.void_type, debug_info_none_id)
            .to_words(&mut self.logical_layout.debug_declarations);

        // todo: version 101 adds cooperative matrices and variable length vectors
        let version_id = self.get_constant_scalar(crate::Literal::U32(100));
        let dwarf_version_id = self.get_constant_scalar(crate::Literal::U32(4));
        let language_id = self.get_constant_scalar(crate::Literal::U32(language as u32));

        let compilation_unit_id = self.id_gen.next();
        Instruction::debug_compilation_unit(
            ext_inst_id,
            self.void_type,
            compilation_unit_id,
            version_id,
            dwarf_version_id,
            debug_source_id,
            language_id,
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        let empty_debug_expression_id = self.id_gen.next();
        Instruction::debug_expression(ext_inst_id, self.void_type, empty_debug_expression_id, &[])
            .to_words(&mut self.logical_layout.debug_declarations);

        let compiler_signature_id = self.id_gen.next();
        self.debug_strings
            .push(Instruction::string("naga", compiler_signature_id));

        Some(NonSemanticDebugInfo {
            ext_inst_id,
            debug_source_id,
            compilation_unit_id,
            debug_info_none_id,
            empty_string_id,
            empty_debug_expression_id,
            compiler_signature_id,
        })
    }

    pub(super) fn emit_debug_global_variables(
        &mut self,
        ir_module: &crate::Module,
        debug_info: Option<&DebugInfoInner>,
    ) {
        let Some(debug_info) = debug_info else {
            return;
        };
        let DebugInfoMode::NonSemantic(ref non_semantic) = debug_info.mode else {
            return;
        };

        let no_flags_id = self.make_debug_flags(DebugInfoFlags::empty());

        for (handle, var) in ir_module.global_variables.iter() {
            let var_id = self.global_variables[handle].var_id;
            if var_id == 0 {
                continue;
            }

            // we dont emit the std140 compat type, but the raw variable
            // type. this is correct, but only because we tag the types
            // with UNKNOWN_PHYSICAL_LAYOUT. renderdoc has no issues with
            // this, because it infers the layout of most types by using
            // spirv disassembly anyways, ignoring the debug information
            // (renderdoc seems to mostly care about local variables)
            let type_id = self.debug_type_id(ir_module, debug_info, var.ty);
            let name_id = self.make_debug_string(var.name.as_deref(), debug_info);

            let location = self.make_debug_sourceloc(
                debug_info,
                non_semantic,
                ir_module.global_variables.get_span(handle),
            );

            let id = self.id_gen.next();
            Instruction::debug_global_variable(
                non_semantic.ext_inst_id,
                self.void_type,
                id,
                name_id,
                type_id,
                location,
                non_semantic.compilation_unit_id,
                non_semantic.empty_string_id,
                var_id,
                no_flags_id,
                None,
            )
            .to_words(&mut self.logical_layout.debug_declarations);
        }
    }

    pub(super) fn emit_debug_entry_point(
        &mut self,
        debug_info: Option<&DebugInfoInner>,
        debug_function_id: Option<Word>,
    ) {
        let (Some(debug_info), Some(debug_function_id)) = (debug_info, debug_function_id) else {
            return;
        };
        let DebugInfoMode::NonSemantic(ref non_semantic) = debug_info.mode else {
            return;
        };

        let debug_entry_point_id = self.id_gen.next();
        Instruction::debug_entry_point(
            non_semantic.ext_inst_id,
            self.void_type,
            debug_entry_point_id,
            debug_function_id,
            non_semantic.compilation_unit_id,
            non_semantic.compiler_signature_id,
            non_semantic.empty_string_id,
            None,
        )
        .to_words(&mut self.logical_layout.debug_declarations);
    }

    fn emit_debug_function_definition(
        &mut self,
        debug_info: Option<&DebugInfoInner>,
        debug_function_id: Option<Word>,
        function_id: Word,
        block: &mut Block,
        insert_at: usize,
    ) {
        let (Some(debug_info), Some(debug_function_id)) = (debug_info, debug_function_id) else {
            return;
        };
        let DebugInfoMode::NonSemantic(ref non_semantic) = debug_info.mode else {
            return;
        };

        let definition_id = self.id_gen.next();
        let definition = Instruction::debug_function_definition(
            non_semantic.ext_inst_id,
            self.void_type,
            definition_id,
            debug_function_id,
            function_id,
        );

        let scope = self.debug_scope_instruction(non_semantic, debug_function_id);

        block.body.insert(insert_at, scope);
        block.body.insert(insert_at, definition);
    }

    pub(super) fn emit_debug_wrapper_function(
        &mut self,
        debug_info: Option<&DebugInfoInner>,
        function_id: Word,
        wrapper_name: &str,
        block: &mut Block,
        insert_at: usize,
    ) -> Option<Word> {
        let debug_info = debug_info?;
        let DebugInfoMode::NonSemantic(ref non_semantic) = debug_info.mode else {
            return None;
        };

        let no_flags_id = self.make_debug_flags(DebugInfoFlags::empty());
        let func_flags_id =
            self.make_debug_flags(DebugInfoFlags::IS_DEFINITION | DebugInfoFlags::ARTIFICIAL);

        let debug_type_id = self.id_gen.next();
        Instruction::debug_type_function(
            non_semantic.ext_inst_id,
            self.void_type,
            debug_type_id,
            no_flags_id,
            self.void_type,
            &[],
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        let location = self.make_debug_sourceloc(debug_info, non_semantic, crate::Span::UNDEFINED);
        let name_id = self.make_debug_string(Some(wrapper_name), debug_info);

        let wrapper_debug_function_id = self.id_gen.next();
        Instruction::debug_function(
            non_semantic.ext_inst_id,
            self.void_type,
            wrapper_debug_function_id,
            name_id,
            debug_type_id,
            location,
            non_semantic.compilation_unit_id,
            non_semantic.empty_string_id,
            func_flags_id,
            location.line,
            None,
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        self.emit_debug_function_definition(
            Some(debug_info),
            Some(wrapper_debug_function_id),
            function_id,
            block,
            insert_at,
        );

        Some(wrapper_debug_function_id)
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn emit_debug_function(
        &mut self,
        ir_module: &crate::Module,
        ir_function: &crate::Function,
        debug_info: Option<&DebugInfoInner>,
        function_id: Word,
        function_span: crate::Span,
        prelude: &mut Block,
        argument_value_ids: impl Fn(usize) -> Word,
    ) -> Option<Word> {
        let debug_info = debug_info?;
        let DebugInfoMode::NonSemantic(ref non_semantic) = debug_info.mode else {
            return None;
        };

        let no_flags_id = self.make_debug_flags(DebugInfoFlags::empty());
        let is_definition_flags_id = self.make_debug_flags(DebugInfoFlags::IS_DEFINITION);

        let return_debug_type_id = ir_function
            .result
            .as_ref()
            .map_or(self.void_type, |result| {
                self.debug_type_id(ir_module, debug_info, result.ty)
            });

        let func_args = ir_function
            .arguments
            .iter()
            .map(|argument| self.debug_type_id(ir_module, debug_info, argument.ty))
            .collect::<Vec<_>>();

        let debug_type_id = self.id_gen.next();
        Instruction::debug_type_function(
            non_semantic.ext_inst_id,
            self.void_type,
            debug_type_id,
            no_flags_id,
            return_debug_type_id,
            &func_args,
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        let location = self.make_debug_sourceloc(debug_info, non_semantic, function_span);
        let name_id = self.make_debug_string(ir_function.name.as_deref(), debug_info);

        let debug_function_id = self.id_gen.next();
        Instruction::debug_function(
            non_semantic.ext_inst_id,
            self.void_type,
            debug_function_id,
            name_id,
            debug_type_id,
            location,
            non_semantic.compilation_unit_id,
            non_semantic.empty_string_id,
            is_definition_flags_id,
            location.line,
            None,
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        let argument_local_variable_ids = ir_function
            .arguments
            .iter()
            .enumerate()
            .map(|(idx, arg)| {
                let argument_name_id = self.make_debug_string(arg.name.as_deref(), debug_info);
                let argument_type_id = self.debug_type_id(ir_module, debug_info, arg.ty);
                let arg_number_id = self.get_constant_scalar(crate::Literal::U32(idx as u32 + 1));

                // todo: would be nice if arguments had their spans
                let argument_span = ir_function
                    .expressions
                    .iter()
                    .find_map(|(handle, expr)| match *expr {
                        crate::Expression::FunctionArgument(i) if i == idx as u32 => {
                            let span = ir_function.expressions.get_span(handle);
                            span.is_defined().then_some(span)
                        }
                        _ => None,
                    })
                    .unwrap_or(function_span);

                let location = self.make_debug_sourceloc(debug_info, non_semantic, argument_span);

                let local_variable_id = self.id_gen.next();
                Instruction::debug_local_variable(
                    non_semantic.ext_inst_id,
                    self.void_type,
                    local_variable_id,
                    argument_name_id,
                    argument_type_id,
                    location,
                    debug_function_id,
                    no_flags_id,
                    Some(arg_number_id),
                )
                .to_words(&mut self.logical_layout.debug_declarations);

                local_variable_id
            })
            .collect::<Vec<_>>();

        // index 0 is after variables and ahead of prelude
        self.emit_debug_function_definition(
            Some(debug_info),
            Some(debug_function_id),
            function_id,
            prelude,
            0,
        );

        // nothing else emits line info in prelude so its fine not to use
        // the deduplicating function (we would need the blockcontext for that)
        let entry_line = if function_span.is_defined() {
            let location = self.make_debug_sourceloc(debug_info, non_semantic, function_span);
            self.debug_line_instruction(non_semantic, location)
        } else {
            self.debug_no_line_instruction(non_semantic)
        };
        // after emit_debug_function_definition
        prelude.body.insert(2, entry_line);

        for (idx, debug_local_variable_id) in argument_local_variable_ids.into_iter().enumerate() {
            // external textures are lowered to 4 SPIR-V parameters, with no single
            // SSA id to bind to; we just skip emitting DebugValue. note that they're
            // still emitted in DebugTypeFunction and DebugLocalVariable, but only as
            // one opaque texture_external type (matching WGSL)
            if ir_module.types[ir_function.arguments[idx].ty]
                .inner
                .is_external_image()
            {
                continue;
            }
            let value_id = argument_value_ids(idx);
            let debug_value_id = self.id_gen.next();
            prelude.body.push(Instruction::debug_value(
                non_semantic.ext_inst_id,
                self.void_type,
                debug_value_id,
                debug_local_variable_id,
                value_id,
                non_semantic.empty_debug_expression_id,
                &[],
            ));
        }

        Some(debug_function_id)
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn emit_debug_local_variable(
        &mut self,
        ir_module: &crate::Module,
        ir_function: &crate::Function,
        handle: Handle<crate::LocalVariable>,
        variable: &crate::LocalVariable,
        variable_id: Word,
        debug_info: Option<&DebugInfoInner>,
        debug_function_id: Option<Word>,
        prelude: &mut Block,
    ) {
        let Some(debug_info) = debug_info else {
            return;
        };
        let DebugInfoMode::NonSemantic(ref non_semantic) = debug_info.mode else {
            return;
        };
        let Some(debug_function_id) = debug_function_id else {
            return;
        };

        let no_flags_id = self.make_debug_flags(DebugInfoFlags::empty());

        let location = self.make_debug_sourceloc(
            debug_info,
            non_semantic,
            ir_function.local_variables.get_span(handle),
        );
        let name_id = self.make_debug_string(variable.name.as_deref(), debug_info);
        let type_id = self.debug_type_id(ir_module, debug_info, variable.ty);

        let local_variable_id = self.id_gen.next();
        Instruction::debug_local_variable(
            non_semantic.ext_inst_id,
            self.void_type,
            local_variable_id,
            name_id,
            type_id,
            location,
            debug_function_id,
            no_flags_id,
            None,
        )
        .to_words(&mut self.logical_layout.debug_declarations);

        let declare_id = self.id_gen.next();
        let declare = Instruction::debug_declare(
            non_semantic.ext_inst_id,
            self.void_type,
            declare_id,
            local_variable_id,
            variable_id,
            non_semantic.empty_debug_expression_id,
            &[],
        );

        prelude.body.push(declare);
    }

    pub(super) fn write_debug_printf(
        &mut self,
        block: &mut Block,
        string: &str,
        format_params: &[Word],
    ) {
        if self.debug_printf.is_none() {
            self.use_extension("SPV_KHR_non_semantic_info");
            let import_id = self.id_gen.next();
            Instruction::ext_inst_import(import_id, "NonSemantic.DebugPrintf")
                .to_words(&mut self.logical_layout.ext_inst_imports);
            self.debug_printf = Some(import_id)
        }

        let import_id = self.debug_printf.unwrap();

        let string_id = self.id_gen.next();
        self.debug_strings
            .push(Instruction::string(string, string_id));

        let mut operands = Vec::with_capacity(1 + format_params.len());
        operands.push(string_id);
        operands.extend_from_slice(format_params);

        let print_id = self.id_gen.next();
        block.body.push(Instruction::ext_inst(
            import_id,
            1,
            self.void_type,
            print_id,
            &operands,
        ));
    }
}
