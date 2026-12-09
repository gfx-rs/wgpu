//! Implicit-layout SPIR-V type variants and boundary conversions.
//!
//! Evaluated SSA values (except single-use implicit-to-implicit `Load` -> `Store`
//! transfers; see `BlockContext::direct_store_target`) and by-value user-defined
//! function parameters and return types use canonical SPIR-V types carrying
//! explicit buffer-layout decorations (`Offset`, `ArrayStride`, `MatrixStride`,
//! plus `ColMajor` on matrix members), whereas pointer parameters use the physical
//! memory layout of their storage class. Variables in `Workgroup` and
//! `TaskPayloadWorkgroupEXT` across all SPIR-V versions, plus `Private` and
//! `Function` starting in SPIR-V 1.5 (see [`Writer::uses_implicit_layout`];
//! `VUID-StandaloneSpirv-None-10684`, `interfaces-explicit-layout-decorations`),
//! use cached undecorated clones instead, converting values on loads, stores, and
//! constant initializers:
//!
//! - Array-free structs within [`MAX_INLINE_LAYOUT_STEPS`] convert inline via
//!   `OpCompositeExtract` and `OpCompositeConstruct` across all SPIR-V versions,
//!   avoiding both by-value composite helper parameters (`gfx-rs/wgpu#10621`)
//!   and Qualcomm Adreno `OpCopyLogical` struct bugs (`crbug.com/566593641`).
//! - Arrays and structs containing arrays use `OpCopyLogical` on SPIR-V 1.4+ and
//!   cached `(src_ptr: *Function, dst_ptr: *Function) -> void` pointer helpers
//!   with `Function`-local `u32` loop counters (avoiding `OpPhi` loop hangs on
//!   ARM Mali-G715, `crbug.com/568850691`) on SPIR-V 1.0–1.3 (`gfx-rs/wgpu#4505`).
//! - Oversized array-free struct graphs exceeding [`MAX_INLINE_LAYOUT_STEPS`]
//!   use the same `*Function` pointer helpers on SPIR-V 1.0–1.4 (covered by
//!   Vulkan's 1.0–1.4 `Function` layout exception) and `OpCopyLogical` on
//!   SPIR-V 1.5+.

use alloc::{vec, vec::Vec};

use arrayvec::ArrayVec;
use spirv::{Op, StorageClass, Word};

use super::{
    reclaimable::Reclaimable, Block, Function, FunctionArgument, Instruction, LocalVariable,
    LookupFunctionType, Writer,
};

/// Maximum copy steps for inline SSA conversion of array-free structs (before
/// falling back to a `*Function` helper on SPIR-V 1.0–1.4 or `OpCopyLogical` on
/// 1.5+), and the per-helper inline budget before delegating child composites to
/// cached sub-helpers.
const MAX_INLINE_LAYOUT_STEPS: usize = 64;
/// Maximum number of over-budget (`steps > inline_budget`) [`LayoutPair::Array`]
/// loops peeled inline inside one `*Function` helper (shared across nested
/// dimensions and sibling struct fields) before staging remaining sub-arrays
/// through `Function` temporaries.
const MAX_INLINE_ARRAY_PEELS: usize = 16;
/// Maximum `OpAccessChain` index depth inside one `*Function` helper (`1` root
/// index + at most [`MAX_INLINE_LAYOUT_STEPS`] inline composite or peeled array steps).
const MAX_POINTER_COPY_DEPTH: usize = MAX_INLINE_LAYOUT_STEPS + 1;
const SATURATED_COPY_STEPS: u8 = (MAX_INLINE_LAYOUT_STEPS + 1) as u8;
const _: () = assert!(MAX_INLINE_ARRAY_PEELS <= MAX_INLINE_LAYOUT_STEPS);
const _: () = assert!(MAX_INLINE_LAYOUT_STEPS < u8::MAX as usize);

/// Return `true` for Naga composite types that may require an undecorated
/// implicit-layout SPIR-V clone (`Constant`/`Pending` arrays and fixed-size
/// structs; matrices carry layout decorations on their enclosing struct member,
/// and runtime-sized arrays, structs ending in a runtime-sized array, or
/// binding arrays only appear in buffer/handle bindings).
pub(super) fn type_has_explicit_layout(
    inner: &crate::TypeInner,
    types: &crate::UniqueArena<crate::Type>,
) -> bool {
    match *inner {
        crate::TypeInner::Array {
            size: crate::ArraySize::Constant(_) | crate::ArraySize::Pending(_),
            ..
        } => true,
        crate::TypeInner::Struct { ref members, .. } => !members.last().is_some_and(|member| {
            matches!(
                types[member.ty].inner,
                crate::TypeInner::Array {
                    size: crate::ArraySize::Dynamic,
                    ..
                }
            )
        }),
        _ => false,
    }
}

#[derive(Clone, Copy)]
enum LayoutPair {
    Array {
        a_base: Word,
        b_base: Word,
        length: Word,
    },
    Struct {
        a_start: u32,
        b_start: u32,
        len: u32,
    },
}

#[derive(Clone, Copy)]
enum LayoutType {
    /// `length` is always a `u32` `OpConstant` emitted by `Writer::get_index_constant`.
    Array {
        base: Word,
        length: Word,
        copy_steps: u8,
    },
    Struct {
        start: u32,
        len: u32,
        contains_array: bool,
        copy_steps: u8,
    },
}

impl LayoutType {
    const fn copy_steps(self) -> u8 {
        match self {
            Self::Array { copy_steps, .. } | Self::Struct { copy_steps, .. } => copy_steps,
        }
    }
}

#[derive(Clone, Copy)]
struct LayoutTypeEntry {
    kind: LayoutType,
    /// Undecorated implicit-layout SPIR-V clone ID for canonical composites, `0` when
    /// not yet materialized, or equal to the map key when the entry is itself an implicit clone.
    implicit: Word,
}

const _: () = assert!(size_of::<LayoutTypeEntry>() <= 16);

#[derive(Clone, Copy)]
enum LayoutConstant {
    Null,
    Composite { start: u32, len: u32 },
}

/// Per-module implicit-layout type/constant tables and reusable traversal stacks.
#[derive(Default)]
pub(super) struct LayoutTables {
    pub(super) enabled: bool,
    types: crate::FastHashMap<Word, LayoutTypeEntry>,
    struct_members: Vec<Word>,
    constants: crate::FastHashMap<Word, LayoutConstant>,
    constant_constituents: Vec<Word>,
    /// Cached `(target_ty, const_id)` constant layout conversions.
    constant_conversions: crate::FastHashMap<(Word, Word), Word>,
    /// Cached `(source_ty, target_ty)` `*Function`-pointer layout conversion helpers.
    conversions: crate::FastHashMap<(Word, Word), Word>,
    pending_types: Vec<(Word, u32)>,
    pending_constants: Vec<(Word, Word, Word, u32)>,
}

impl Reclaimable for LayoutTables {
    fn reclaim(self) -> Self {
        if !self.enabled {
            return self;
        }
        Self {
            enabled: false,
            types: self.types.reclaim(),
            struct_members: self.struct_members.reclaim(),
            constants: self.constants.reclaim(),
            constant_constituents: self.constant_constituents.reclaim(),
            constant_conversions: self.constant_conversions.reclaim(),
            conversions: self.conversions.reclaim(),
            pending_types: self.pending_types.reclaim(),
            pending_constants: self.pending_constants.reclaim(),
        }
    }
}

impl LayoutTables {
    pub(super) fn record_array(&mut self, id: Word, base: Word, length: Word) {
        if self.enabled {
            let base_steps = self
                .types
                .get(&base)
                .map_or(0, |entry| entry.kind.copy_steps());
            let copy_steps = base_steps.saturating_add(1).min(SATURATED_COPY_STEPS);
            self.types.insert(
                id,
                LayoutTypeEntry {
                    kind: LayoutType::Array {
                        base,
                        length,
                        copy_steps,
                    },
                    implicit: 0,
                },
            );
        }
    }

    pub(super) fn record_struct(&mut self, id: Word, members: &[Word]) {
        // `Writer::write_logical_layout` iterates `ir_module.types` in `UniqueArena`
        // topological order (via `write_type_declaration_arena`), so member types are
        // registered before their enclosing struct.
        if self.enabled {
            let mut contains_array = false;
            let mut copy_steps = members.len().min(usize::from(SATURATED_COPY_STEPS)) as u8;
            for &member in members {
                if let Some(&member_entry) = self.types.get(&member) {
                    contains_array |= matches!(
                        member_entry.kind,
                        LayoutType::Array { .. }
                            | LayoutType::Struct {
                                contains_array: true,
                                ..
                            }
                    );
                    copy_steps = copy_steps
                        .saturating_add(member_entry.kind.copy_steps())
                        .min(SATURATED_COPY_STEPS);
                }
            }
            let start = self.struct_members.len() as u32;
            let len = members.len() as u32;
            self.struct_members.extend_from_slice(members);
            self.types.insert(
                id,
                LayoutTypeEntry {
                    kind: LayoutType::Struct {
                        start,
                        len,
                        contains_array,
                        copy_steps,
                    },
                    implicit: 0,
                },
            );
        }
    }

    pub(super) fn record_constant_composite(
        &mut self,
        id: Word,
        type_id: Word,
        constituents: &[Word],
    ) {
        if self.enabled && self.types.contains_key(&type_id) {
            let start = self.constant_constituents.len() as u32;
            let len = constituents.len() as u32;
            self.constant_constituents.extend_from_slice(constituents);
            self.constants
                .insert(id, LayoutConstant::Composite { start, len });
        }
    }

    pub(super) fn record_constant_null(&mut self, id: Word, type_id: Word) {
        // Constant conversions only map canonical constants to implicit types, so skip
        // implicit-clone entries (`entry.implicit == type_id`) to keep `self.constants`
        // empty for zero-initialized implicit variables.
        if self.enabled
            && self
                .types
                .get(&type_id)
                .is_some_and(|entry| entry.implicit != type_id)
        {
            self.constants.insert(id, LayoutConstant::Null);
        }
    }

    fn composite_pair(&self, source: Word, target: Word) -> LayoutPair {
        match (self.types[&source].kind, self.types[&target].kind) {
            (
                LayoutType::Array {
                    base: a_base,
                    length: a_len,
                    ..
                },
                LayoutType::Array {
                    base: b_base,
                    length: b_len,
                    ..
                },
            ) => {
                debug_assert_eq!(a_len, b_len);
                LayoutPair::Array {
                    a_base,
                    b_base,
                    length: a_len,
                }
            }
            (
                LayoutType::Struct {
                    start: a_start,
                    len: a_len,
                    ..
                },
                LayoutType::Struct {
                    start: b_start,
                    len: b_len,
                    ..
                },
            ) => {
                debug_assert_eq!(a_len, b_len);
                LayoutPair::Struct {
                    a_start,
                    b_start,
                    len: a_len,
                }
            }
            _ => unreachable!("layout conversion requires matching sized composite types"),
        }
    }

    fn struct_member_pair(
        &self,
        a_start: u32,
        b_start: u32,
        len: u32,
        index: usize,
    ) -> (Word, Word) {
        debug_assert!(index < len as usize);
        (
            self.struct_members[a_start as usize + index],
            self.struct_members[b_start as usize + index],
        )
    }

    fn pair_member_at(&self, pair: LayoutPair, index: usize) -> (Word, Word) {
        match pair {
            LayoutPair::Array { a_base, b_base, .. } => (a_base, b_base),
            LayoutPair::Struct {
                a_start,
                b_start,
                len,
            } => self.struct_member_pair(a_start, b_start, len, index),
        }
    }
}

impl Writer {
    /// Return `true` when this backend emits undecorated implicit-layout types for `class`.
    ///
    /// Without `SPV_KHR_workgroup_memory_explicit_layout` (which applies only to
    /// `Block`-decorated `Workgroup` structs), Vulkan forbids `Offset`, `ArrayStride`,
    /// and `MatrixStride` on `Workgroup` and `TaskPayloadWorkgroupEXT` variables in all
    /// SPIR-V versions
    /// (`VUID-StandaloneSpirv-None-10684`, `interfaces-explicit-layout-decorations`),
    /// and drops its exception for `Private` and `Function` variables starting in
    /// SPIR-V 1.5 (`0x10500`).
    pub(super) const fn uses_implicit_layout(&self, class: StorageClass) -> bool {
        matches!(
            class,
            StorageClass::Workgroup | StorageClass::TaskPayloadWorkgroupEXT
        ) || (self.physical_layout.version >= 0x10500
            && matches!(class, StorageClass::Private | StorageClass::Function))
    }

    /// Enable composite layout tables conservatively on SPIR-V 1.5+ (whenever
    /// `ir_module.types` contains any explicit-layout composite, avoiding a full
    /// function-body scan for `Function`/`Private` locals and spills), and on
    /// SPIR-V 1.0–1.4 only when an active global (`ep_info`) or a standalone
    /// `TypeInner::Pointer` in `ir_module.types` targets an implicit-layout
    /// composite, keeping skipped shaders and unaffected 1.0–1.4 entry points
    /// allocation-free.
    pub(super) fn init_layout_tables(
        &mut self,
        ir_module: &crate::Module,
        mod_info: &crate::valid::ModuleInfo,
        ep_index: Option<usize>,
    ) {
        if self.uses_implicit_layout(StorageClass::Function) {
            self.layout.enabled = ir_module
                .types
                .iter()
                .any(|(_, ty)| type_has_explicit_layout(&ty.inner, &ir_module.types));
            return;
        }

        // `write_logical_layout` emits all `ir_module.types`, so check standalone pointers too.
        let ep_info = ep_index.map(|index| mod_info.get_entry_point(index));
        self.layout.enabled = ir_module.global_variables.iter().any(|(handle, var)| {
            ep_info.is_none_or(|info| !info[handle].is_empty())
                && self.uses_implicit_layout(super::helpers::map_storage_class(var.space))
                && type_has_explicit_layout(&ir_module.types[var.ty].inner, &ir_module.types)
        }) || ir_module.types.iter().any(|(_, ty)| {
            matches!(
                ty.inner,
                crate::TypeInner::Pointer { base, space }
                    if self.uses_implicit_layout(super::helpers::map_storage_class(space))
                        && type_has_explicit_layout(&ir_module.types[base].inner, &ir_module.types)
            )
        });
    }

    pub(super) fn write_implicit_struct_debug_names(&mut self, ir_module: &crate::Module) {
        if self.layout.types.is_empty() {
            return;
        }
        for (handle, ty) in ir_module.types.iter() {
            let crate::TypeInner::Struct { ref members, .. } = ty.inner else {
                continue;
            };
            let canonical = self.lookup_type[&super::LookupType::Handle(handle)];
            let Some(&entry) = self.layout.types.get(&canonical) else {
                continue;
            };
            if entry.implicit == 0 {
                continue;
            }
            for (index, member) in members.iter().enumerate() {
                if let Some(ref name) = member.name {
                    Instruction::member_name(entry.implicit, index as u32, name)
                        .to_words(&mut self.logical_layout.debugs);
                }
            }
            if let Some(ref name) = ty.name {
                Instruction::name(entry.implicit, name).to_words(&mut self.logical_layout.debugs);
            }
        }
    }

    pub(super) fn get_implicit_layout_type_id(&mut self, canonical: Word) -> Word {
        let Some(&entry) = self.layout.types.get(&canonical) else {
            return canonical;
        };
        if entry.implicit != 0 {
            return entry.implicit;
        }
        let mut pending = core::mem::take(&mut self.layout.pending_types);
        let mut current = (canonical, 0);
        let result = loop {
            let (source, next_child) = current;
            let entry = self.layout.types[&source];
            debug_assert_eq!(entry.implicit, 0);
            let (target, implicit_kind) = match entry.kind {
                LayoutType::Array {
                    base,
                    length,
                    copy_steps,
                } => {
                    let implicit_base = match self.layout.types.get(&base) {
                        None => base,
                        Some(base_entry) if base_entry.implicit != 0 => base_entry.implicit,
                        Some(_) => {
                            debug_assert_eq!(next_child, 0);
                            pending.push((source, 1));
                            current = (base, 0);
                            continue;
                        }
                    };
                    let target = self.id_gen.next();
                    Instruction::type_array(target, implicit_base, length)
                        .to_words(&mut self.logical_layout.declarations);
                    (
                        target,
                        LayoutType::Array {
                            base: implicit_base,
                            length,
                            copy_steps,
                        },
                    )
                }
                LayoutType::Struct {
                    start,
                    len,
                    contains_array,
                    copy_steps,
                } => {
                    let members = &self.layout.struct_members[start as usize..][..len as usize];
                    if let Some((offset, &member)) = members[next_child as usize..]
                        .iter()
                        .enumerate()
                        .find(|&(_, &m)| self.layout.types.get(&m).is_some_and(|e| e.implicit == 0))
                    {
                        pending.push((source, next_child + offset as u32 + 1));
                        current = (member, 0);
                        continue;
                    }
                    let target = self.id_gen.next();
                    let new_start = self.layout.struct_members.len() as u32;
                    self.layout.struct_members.reserve(len as usize);
                    for i in 0..len as usize {
                        let member = self.layout.struct_members[start as usize + i];
                        let implicit_member = match self.layout.types.get(&member) {
                            Some(entry) => {
                                debug_assert_ne!(entry.implicit, 0);
                                entry.implicit
                            }
                            None => member,
                        };
                        self.layout.struct_members.push(implicit_member);
                    }
                    Instruction::type_struct(
                        target,
                        &self.layout.struct_members[new_start as usize..],
                    )
                    .to_words(&mut self.logical_layout.declarations);
                    (
                        target,
                        LayoutType::Struct {
                            start: new_start,
                            len,
                            contains_array,
                            copy_steps,
                        },
                    )
                }
            };
            debug_assert_ne!(source, target);
            debug_assert_ne!(target, 0);
            self.layout.types.insert(
                target,
                LayoutTypeEntry {
                    kind: implicit_kind,
                    implicit: target,
                },
            );
            self.layout.types.get_mut(&source).unwrap().implicit = target;
            let Some(next) = pending.pop() else {
                debug_assert_eq!(source, canonical);
                break target;
            };
            current = next;
        };
        self.layout.pending_types = pending;
        result
    }

    pub(super) fn get_memory_type_id(&mut self, canonical: Word, class: StorageClass) -> Word {
        if self.layout.enabled && self.uses_implicit_layout(class) {
            self.get_implicit_layout_type_id(canonical)
        } else {
            canonical
        }
    }

    fn convert_layout_constant_inner(
        &mut self,
        source_ty: Word,
        target_ty: Word,
        id: Word,
        root: LayoutConstant,
    ) -> Word {
        debug_assert_ne!(source_ty, target_ty);
        debug_assert_ne!(self.layout.types[&source_ty].implicit, source_ty);
        debug_assert_eq!(self.layout.types[&target_ty].implicit, target_ty);
        let LayoutConstant::Composite { .. } = root else {
            return self.get_constant_null(target_ty);
        };
        if let Some(&result) = self.layout.constant_conversions.get(&(target_ty, id)) {
            return result;
        }
        let mut pending = core::mem::take(&mut self.layout.pending_constants);
        let mut current = (source_ty, target_ty, id, 0);
        let result = loop {
            let (source, target, value, next_index) = current;
            debug_assert_ne!(source, target);
            debug_assert!(!self
                .layout
                .constant_conversions
                .contains_key(&(target, value)));
            let converted = match self.layout.constants[&value] {
                LayoutConstant::Null => self.get_constant_null(target),
                LayoutConstant::Composite {
                    start: val_start,
                    len: val_len,
                } => {
                    let pair = self.layout.composite_pair(source, target);
                    let constituents = &self.layout.constant_constituents[val_start as usize..]
                        [..val_len as usize];
                    if let Some((idx, a, b, child)) = constituents
                        .iter()
                        .enumerate()
                        .skip(next_index as usize)
                        .find_map(|(i, &child)| {
                            let (a, b) = self.layout.pair_member_at(pair, i);
                            (a != b && !self.layout.constant_conversions.contains_key(&(b, child)))
                                .then_some((i + 1, a, b, child))
                        })
                    {
                        pending.push((source, target, value, idx as u32));
                        current = (a, b, child, 0);
                        continue;
                    }
                    let composite = self.id_gen.next();
                    let mut instruction = Instruction::new(Op::ConstantComposite);
                    instruction.set_type(target);
                    instruction.set_result(composite);
                    instruction.operands.reserve(constituents.len());
                    for (i, &child) in constituents.iter().enumerate() {
                        let (a, b) = self.layout.pair_member_at(pair, i);
                        instruction.add_operand(if a == b {
                            child
                        } else {
                            self.layout.constant_conversions[&(b, child)]
                        });
                    }
                    instruction.to_words(&mut self.logical_layout.declarations);
                    composite
                }
            };
            self.layout
                .constant_conversions
                .insert((target, value), converted);
            let Some(next) = pending.pop() else {
                debug_assert_eq!((target, value), (target_ty, id));
                break converted;
            };
            current = next;
        };
        self.layout.pending_constants = pending;
        result
    }

    pub(super) fn convert_layout_constant(
        &mut self,
        source_ty: Word,
        target_ty: Word,
        id: Word,
    ) -> Word {
        if source_ty == target_ty {
            return id;
        }
        let root = self.layout.constants[&id];
        self.convert_layout_constant_inner(source_ty, target_ty, id, root)
    }

    /// Convert a runtime SSA value `id` from `source_ty` to `target_ty` via inline struct
    /// extraction/construction, `OpCopyLogical`, or a cached `*Function` pointer helper call.
    pub(super) fn convert_layout_runtime_value(
        &mut self,
        source_ty: Word,
        target_ty: Word,
        id: Word,
        function: &mut Function,
        block: &mut Block,
    ) -> Word {
        if source_ty == target_ty {
            return id;
        }
        let min_copy_logical = match self.layout.types[&source_ty].kind {
            LayoutType::Struct {
                contains_array: false,
                copy_steps,
                ..
            } => {
                if usize::from(copy_steps) <= MAX_INLINE_LAYOUT_STEPS {
                    let mut scratch = ArrayVec::<Word, MAX_INLINE_LAYOUT_STEPS>::new();
                    return self.write_inline_struct_layout_conversion(
                        source_ty,
                        target_ty,
                        id,
                        &mut scratch,
                        &mut block.body,
                    );
                }
                // Pre-1.5 Vulkan permits explicit-layout `Function` temporaries, so oversized
                // structs use `*Function` helpers (Adreno `OpCopyLogical`, crbug.com/566593641).
                0x10500
            }
            _ => 0x10400,
        };
        if self.physical_layout.version >= min_copy_logical {
            let result = self.id_gen.next();
            block
                .body
                .push(Instruction::unary(Op::CopyLogical, target_ty, result, id));
            result
        } else {
            let helper = self.get_layout_conversion_function(source_ty, target_ty);
            self.emit_pointer_helper_call(
                helper,
                source_ty,
                target_ty,
                id,
                function,
                &mut block.body,
            )
        }
    }

    /// Convert `id` from `source_ty` to `target_ty`, folding registered composite/null
    /// constants before falling back to [`Self::convert_layout_runtime_value`].
    pub(super) fn convert_layout_value(
        &mut self,
        source_ty: Word,
        target_ty: Word,
        id: Word,
        function: &mut Function,
        block: &mut Block,
    ) -> Word {
        if source_ty == target_ty {
            return id;
        }
        if let Some(&root) = self.layout.constants.get(&id) {
            return self.convert_layout_constant_inner(source_ty, target_ty, id, root);
        }
        self.convert_layout_runtime_value(source_ty, target_ty, id, function, block)
    }

    // Recursion depth and simultaneous `scratch` occupancy <= MAX_INLINE_LAYOUT_STEPS (64),
    // gated by `LayoutType::copy_steps`.
    fn write_inline_struct_layout_conversion(
        &mut self,
        source_ty: Word,
        target_ty: Word,
        value_id: Word,
        scratch: &mut ArrayVec<Word, MAX_INLINE_LAYOUT_STEPS>,
        body: &mut Vec<Instruction>,
    ) -> Word {
        debug_assert_ne!(source_ty, target_ty);
        let LayoutPair::Struct {
            a_start,
            b_start,
            len,
        } = self.layout.composite_pair(source_ty, target_ty)
        else {
            unreachable!("inline struct conversion only applies to array-free structs");
        };
        let base = scratch.len();
        for index in 0..len as usize {
            let (member_source, member_target) =
                self.layout.struct_member_pair(a_start, b_start, len, index);
            let extracted = self.id_gen.next();
            body.push(Instruction::composite_extract(
                member_source,
                extracted,
                value_id,
                &[index as u32],
            ));
            let converted = if member_source == member_target {
                extracted
            } else {
                self.write_inline_struct_layout_conversion(
                    member_source,
                    member_target,
                    extracted,
                    scratch,
                    body,
                )
            };
            scratch.push(converted);
        }
        let result = self.id_gen.next();
        body.push(Instruction::composite_construct(
            target_ty,
            result,
            &scratch[base..],
        ));
        scratch.truncate(base);
        result
    }

    fn get_layout_temporary(&mut self, function: &mut Function, value_ty: Word) -> Word {
        function
            .layout_temporaries
            .entry(value_ty)
            .or_insert_with(|| {
                let pointer_type_id = self.get_pointer_type_id(value_ty, StorageClass::Function);
                let id = self.id_gen.next();
                LocalVariable {
                    id,
                    instruction: Instruction::variable(
                        pointer_type_id,
                        id,
                        StorageClass::Function,
                        None,
                    ),
                }
            })
            .id
    }

    // Only called on SPIR-V 1.0–1.4, where Vulkan still allows explicit-layout
    // `Function` temporaries (`layout_temporaries`) for either side of the copy.
    fn emit_pointer_helper_call(
        &mut self,
        helper: Word,
        source_ty: Word,
        target_ty: Word,
        id: Word,
        function: &mut Function,
        body: &mut Vec<Instruction>,
    ) -> Word {
        debug_assert!(self.physical_layout.version < 0x10500);
        debug_assert_ne!(source_ty, target_ty);
        let src_var = self.get_layout_temporary(function, source_ty);
        let dst_var = self.get_layout_temporary(function, target_ty);
        debug_assert_ne!(src_var, dst_var);
        body.push(Instruction::store(src_var, id, None));
        let call_id = self.id_gen.next();
        body.push(Instruction::function_call(
            self.void_type,
            call_id,
            helper,
            &[src_var, dst_var],
        ));
        let result = self.id_gen.next();
        body.push(Instruction::load(target_ty, result, dst_var, None));
        result
    }

    fn get_layout_conversion_function(&mut self, source_ty: Word, target_ty: Word) -> Word {
        if let Some(&function) = self.layout.conversions.get(&(source_ty, target_ty)) {
            return function;
        }
        let root_id = self.id_gen.next();
        self.layout
            .conversions
            .insert((source_ty, target_ty), root_id);
        let mut pending = Vec::new();
        let mut current = (source_ty, target_ty, root_id);
        loop {
            let (source, target, function_id) = current;
            debug_assert_ne!(source, target);
            let fun =
                self.write_layout_conversion_function(source, target, function_id, &mut pending);
            fun.to_words(&mut self.logical_layout.function_definitions);
            let Some(next) = pending.pop() else {
                break;
            };
            current = next;
        }
        root_id
    }

    fn write_layout_conversion_function(
        &mut self,
        source_ty: Word,
        target_ty: Word,
        function_id: Word,
        pending: &mut Vec<(Word, Word, Word)>,
    ) -> Function {
        let src_ptr_ty = self.get_pointer_type_id(source_ty, StorageClass::Function);
        let dst_ptr_ty = self.get_pointer_type_id(target_ty, StorageClass::Function);
        let void_ty = self.void_type;
        let function_type = self.get_function_type(LookupFunctionType {
            parameter_type_ids: vec![src_ptr_ty, dst_ptr_ty],
            return_type_id: void_ty,
        });
        let src_ptr = self.id_gen.next();
        let dst_ptr = self.id_gen.next();
        let mut function = Function {
            signature: Some(Instruction::function(
                void_ty,
                function_id,
                spirv::FunctionControl::empty(),
                function_type,
            )),
            parameters: vec![
                FunctionArgument {
                    instruction: Instruction::function_parameter(src_ptr_ty, src_ptr),
                    handle_id: 0,
                    copy_id: None,
                },
                FunctionArgument {
                    instruction: Instruction::function_parameter(dst_ptr_ty, dst_ptr),
                    handle_id: 0,
                    copy_id: None,
                },
            ],
            ..Default::default()
        };
        let mut block = Block::new(self.id_gen.next());
        let pair = self.layout.composite_pair(source_ty, target_ty);
        let inline_budget = match pair {
            LayoutPair::Array { .. } => MAX_INLINE_LAYOUT_STEPS,
            LayoutPair::Struct { len, .. } => MAX_INLINE_LAYOUT_STEPS.saturating_sub(len as usize),
        };
        let mut ctx = PointerCopyCtx {
            src_ptr,
            dst_ptr,
            indices: ArrayVec::new(),
            loop_depth: 0,
            inline_budget,
            peel_budget: MAX_INLINE_ARRAY_PEELS,
            pending,
            function: &mut function,
            block: &mut block,
        };

        match pair {
            LayoutPair::Array {
                a_base,
                b_base,
                length,
            } => {
                self.write_pointer_array_loop(a_base, b_base, length, &mut ctx);
            }
            LayoutPair::Struct {
                a_start,
                b_start,
                len,
            } => {
                for index in 0..len as usize {
                    let (a, b) = self.layout.struct_member_pair(a_start, b_start, len, index);
                    let member_idx = self.get_index_constant(index as u32);
                    ctx.indices.push(member_idx);
                    self.write_pointer_copy(a, b, &mut ctx);
                    ctx.indices.pop();
                }
            }
        }

        function.consume(block, Instruction::return_void());
        function
    }

    fn write_leaf_pointer_copy(&mut self, leaf_ty: Word, ctx: &mut PointerCopyCtx<'_>) {
        let ptr_ty = self.get_pointer_type_id(leaf_ty, StorageClass::Function);
        let src_leaf_ptr = self.id_gen.next();
        let dst_leaf_ptr = self.id_gen.next();
        ctx.block.body.push(Instruction::access_chain(
            ptr_ty,
            src_leaf_ptr,
            ctx.src_ptr,
            &ctx.indices,
        ));
        ctx.block.body.push(Instruction::access_chain(
            ptr_ty,
            dst_leaf_ptr,
            ctx.dst_ptr,
            &ctx.indices,
        ));
        let loaded = self.id_gen.next();
        ctx.block
            .body
            .push(Instruction::load(leaf_ty, loaded, src_leaf_ptr, None));
        ctx.block
            .body
            .push(Instruction::store(dst_leaf_ptr, loaded, None));
    }

    fn write_delegated_pointer_copy(
        &mut self,
        source_ty: Word,
        target_ty: Word,
        ctx: &mut PointerCopyCtx<'_>,
    ) {
        let src_child_ptr_ty = self.get_pointer_type_id(source_ty, StorageClass::Function);
        let dst_child_ptr_ty = self.get_pointer_type_id(target_ty, StorageClass::Function);
        let src_child_ptr = self.id_gen.next();
        let dst_child_ptr = self.id_gen.next();
        ctx.block.body.push(Instruction::access_chain(
            src_child_ptr_ty,
            src_child_ptr,
            ctx.src_ptr,
            &ctx.indices,
        ));
        ctx.block.body.push(Instruction::access_chain(
            dst_child_ptr_ty,
            dst_child_ptr,
            ctx.dst_ptr,
            &ctx.indices,
        ));
        let loaded = self.id_gen.next();
        ctx.block
            .body
            .push(Instruction::load(source_ty, loaded, src_child_ptr, None));
        // SPIR-V §2.16.1 requires `Function`-class pointer arguments to `OpFunctionCall`
        // to be memory object declarations (`OpVariable` or `OpFunctionParameter`), never
        // `OpAccessChain` results, so stage through `layout_temporaries`.
        let helper = *self
            .layout
            .conversions
            .entry((source_ty, target_ty))
            .or_insert_with(|| {
                let id = self.id_gen.next();
                ctx.pending.push((source_ty, target_ty, id));
                id
            });
        let converted = self.emit_pointer_helper_call(
            helper,
            source_ty,
            target_ty,
            loaded,
            ctx.function,
            &mut ctx.block.body,
        );
        ctx.block
            .body
            .push(Instruction::store(dst_child_ptr, converted, None));
    }

    fn write_pointer_array_loop(
        &mut self,
        elem_source_ty: Word,
        elem_target_ty: Word,
        length: Word,
        ctx: &mut PointerCopyCtx<'_>,
    ) {
        let zero = self.get_index_constant(0);
        let one = self.get_index_constant(1);
        let u32_ty = self.get_u32_type_id();
        let bool_ty = self.get_bool_type_id();
        let loop_var = match ctx.function.force_loop_bounding_vars.get(ctx.loop_depth) {
            Some(var) => var.id,
            None => {
                let u32_ptr_ty = self.get_pointer_type_id(u32_ty, StorageClass::Function);
                let var_id = self.id_gen.next();
                ctx.function.force_loop_bounding_vars.push(LocalVariable {
                    id: var_id,
                    instruction: Instruction::variable(
                        u32_ptr_ty,
                        var_id,
                        StorageClass::Function,
                        None,
                    ),
                });
                var_id
            }
        };

        let header_label = self.id_gen.next();
        let body_label = self.id_gen.next();
        let continuing_label = self.id_gen.next();
        let merge_label = self.id_gen.next();

        // Store and reload the `u32` counter through a `Function` variable rather than
        // an `OpPhi` in the loop header (`OpPhi` range loops hang ARM Mali-G715 drivers;
        // see crbug.com/568850691).
        ctx.block
            .body
            .push(Instruction::store(loop_var, zero, None));
        let prev_block = core::mem::replace(ctx.block, Block::new(header_label));
        ctx.function
            .consume(prev_block, Instruction::branch(header_label));

        let index = self.id_gen.next();
        ctx.block
            .body
            .push(Instruction::load(u32_ty, index, loop_var, None));
        let condition = self.id_gen.next();
        ctx.block.body.push(Instruction::binary(
            Op::ULessThan,
            bool_ty,
            condition,
            index,
            length,
        ));
        ctx.block.body.push(Instruction::loop_merge(
            merge_label,
            continuing_label,
            spirv::SelectionControl::empty(),
        ));
        let header_block = core::mem::replace(ctx.block, Block::new(body_label));
        ctx.function.consume(
            header_block,
            Instruction::branch_conditional(condition, body_label, merge_label),
        );

        ctx.indices.push(index);
        ctx.loop_depth += 1;
        self.write_pointer_copy(elem_source_ty, elem_target_ty, ctx);
        ctx.loop_depth -= 1;
        ctx.indices.pop();

        let body_end_block = core::mem::replace(ctx.block, Block::new(continuing_label));
        ctx.function
            .consume(body_end_block, Instruction::branch(continuing_label));

        let next = self.id_gen.next();
        ctx.block
            .body
            .push(Instruction::binary(Op::IAdd, u32_ty, next, index, one));
        ctx.block
            .body
            .push(Instruction::store(loop_var, next, None));
        let continuing_block = core::mem::replace(ctx.block, Block::new(merge_label));
        ctx.function
            .consume(continuing_block, Instruction::branch(header_label));
    }

    // Recursion depth <= MAX_POINTER_COPY_DEPTH (65), gated by `inline_budget` and `peel_budget`.
    fn write_pointer_copy(
        &mut self,
        source_ty: Word,
        target_ty: Word,
        ctx: &mut PointerCopyCtx<'_>,
    ) {
        if source_ty == target_ty {
            self.write_leaf_pointer_copy(source_ty, ctx);
            return;
        }
        let steps = usize::from(self.layout.types[&source_ty].kind.copy_steps());
        match self.layout.composite_pair(source_ty, target_ty) {
            LayoutPair::Array {
                a_base,
                b_base,
                length,
            } => {
                if steps <= ctx.inline_budget {
                    ctx.inline_budget -= 1;
                    self.write_pointer_array_loop(a_base, b_base, length, ctx);
                } else if ctx.peel_budget > 0 {
                    ctx.peel_budget -= 1;
                    ctx.inline_budget = ctx.inline_budget.saturating_sub(1);
                    self.write_pointer_array_loop(a_base, b_base, length, ctx);
                } else {
                    ctx.inline_budget = ctx.inline_budget.saturating_sub(1);
                    self.write_delegated_pointer_copy(source_ty, target_ty, ctx);
                }
            }
            LayoutPair::Struct {
                a_start,
                b_start,
                len,
            } => {
                if steps <= ctx.inline_budget {
                    ctx.inline_budget -= len as usize;
                    for index in 0..len as usize {
                        let (a, b) = self.layout.struct_member_pair(a_start, b_start, len, index);
                        let member_idx = self.get_index_constant(index as u32);
                        ctx.indices.push(member_idx);
                        self.write_pointer_copy(a, b, ctx);
                        ctx.indices.pop();
                    }
                } else {
                    ctx.inline_budget = ctx.inline_budget.saturating_sub(1);
                    self.write_delegated_pointer_copy(source_ty, target_ty, ctx);
                }
            }
        }
    }
}

struct PointerCopyCtx<'a> {
    src_ptr: Word,
    dst_ptr: Word,
    indices: ArrayVec<Word, MAX_POINTER_COPY_DEPTH>,
    loop_depth: usize,
    inline_budget: usize,
    peel_budget: usize,
    pending: &'a mut Vec<(Word, Word, Word)>,
    function: &'a mut Function,
    block: &'a mut Block,
}

#[cfg(all(test, feature = "wgsl-in"))]
mod tests {
    use alloc::vec::Vec;

    use super::super::{Options, PipelineOptions, Writer};
    use crate::valid::{Capabilities, ValidationFlags, Validator};

    #[track_caller]
    fn compile_with_writer(
        src: &str,
        lang_version: (u8, u8),
        pipeline_options: Option<&PipelineOptions>,
    ) -> Writer {
        let module = crate::front::wgsl::parse_str(src).unwrap();
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap();
        let mut writer = Writer::new(&Options {
            lang_version,
            ..Options::default()
        })
        .unwrap();
        let mut words = Vec::new();
        writer
            .write(&module, &info, pipeline_options, &None, &mut words)
            .unwrap();
        writer
    }

    #[test]
    fn layout_tables_skip_modules_without_implicit_composites() {
        let scalar_only = "
            struct RtBuf { count: u32, rt: array<vec4<f32>> }
            @group(0) @binding(0) var<storage, read_write> rt: array<vec4<f32>>;
            @group(0) @binding(1) var<storage, read_write> rt_buf: RtBuf;
            var<workgroup> wg_scalar: u32;
            var<private> priv_vec: vec4<f32>;
            @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i: u32) {
                rt[i].x += f32(wg_scalar + rt_buf.count) + priv_vec.x + rt_buf.rt[i].y;
            }
        ";
        assert!(
            !compile_with_writer(scalar_only, (1, 5), None)
                .layout
                .enabled
        );

        let mixed_rt = "
            struct Inner { @size(16) a: u32, b: u32 }
            struct MixedRt { hdr: Inner, rt: array<vec4<f32>> }
            @group(0) @binding(0) var<storage, read_write> buf: MixedRt;
            @compute @workgroup_size(1) fn main() {
                var local: Inner = buf.hdr;
                buf.hdr = local;
            }
        ";
        assert!(compile_with_writer(mixed_rt, (1, 5), None).layout.enabled);

        let buffer_only = "
            struct Buf { @align(32) v: vec4<f32>, arr: array<vec4<f32>, 4>, tail: vec2<f32> }
            @group(0) @binding(0) var<storage, read_write> b: Buf;
            @group(0) @binding(1) var<storage, read> rt: array<vec4<f32>>;
            var<workgroup> wg_scalar: u32;
            var<private> priv_vec: vec4<f32>;
            @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i: u32) {
                b.v.x += f32(wg_scalar) + priv_vec.x + b.arr[i].x + rt[i].x;
            }
        ";
        let w = compile_with_writer(buffer_only, (1, 4), None);
        assert!(!w.layout.enabled);
        assert_eq!(w.layout.types.capacity(), 0);

        let multi_ep = "
            struct S { @size(16) a: u32, b: u32 }
            var<workgroup> wg: S;
            @compute @workgroup_size(1) fn cs_main() { wg.a = 1u; }
            @vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
        ";
        let vs_opts = PipelineOptions {
            shader_stage: crate::ShaderStage::Vertex,
            entry_point: "vs_main".into(),
        };
        let cs_opts = PipelineOptions {
            shader_stage: crate::ShaderStage::Compute,
            entry_point: "cs_main".into(),
        };
        assert!(
            !compile_with_writer(multi_ep, (1, 4), Some(&vs_opts))
                .layout
                .enabled
        );
        assert!(
            compile_with_writer(multi_ep, (1, 4), Some(&cs_opts))
                .layout
                .enabled
        );

        let private_only = "
            struct S { @size(16) a: u32, b: u32 }
            var<private> p: S;
            fn f(q: ptr<private, S>, r: ptr<function, S>) -> u32 { return (*q).a + (*r).b; }
            @compute @workgroup_size(1) fn main() { var local: S; p.a = f(&p, &local); }
        ";
        assert!(
            !compile_with_writer(private_only, (1, 4), None)
                .layout
                .enabled
        );
        assert!(
            compile_with_writer(private_only, (1, 5), None)
                .layout
                .enabled
        );

        let composite_task_payload = "
            enable wgpu_mesh_shader;
            struct Payload { @size(16) count: u32, values: array<u32, 2> }
            var<task_payload> payload: Payload;
            @task @payload(payload) @workgroup_size(1)
            fn ts_main() -> @builtin(mesh_task_size) vec3<u32> {
                payload.count = 2u;
                return vec3<u32>(1u, 1u, 1u);
            }
        ";
        assert!(
            compile_with_writer(composite_task_payload, (1, 4), None)
                .layout
                .enabled
        );

        let pending_override = "
            override N: u32 = 4u;
            var<workgroup> wg: array<u32, N>;
            @compute @workgroup_size(1) fn main() { wg[0] = 1u; }
        ";
        for version in [(1, 4), (1, 5)] {
            assert!(
                compile_with_writer(pending_override, version, None)
                    .layout
                    .enabled
            );
        }
    }

    #[test]
    fn local_init_unfolded_override_returns_error() {
        // `process_overrides` leaves `bitcast<u32>(K)` unfolded inside `LocalVariable::init`,
        // which passes `validate_resolved_overrides` and must return `Err(Error::Override)`.
        let bitcast_override = "
            override K: f32 = 1.0;
            struct S { @size(16) a: u32, b: u32 }
            @compute @workgroup_size(1) fn main() { var local: S = S(bitcast<u32>(K), 2u); }
        ";
        let module = crate::front::wgsl::parse_str(bitcast_override).unwrap();
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap();
        let (resolved, resolved_info) = crate::back::pipeline_constants::process_overrides(
            &module,
            &info,
            None,
            &Default::default(),
        )
        .unwrap();
        assert!(matches!(
            super::super::write_vec(
                &resolved,
                &resolved_info,
                &Options {
                    lang_version: (1, 5),
                    ..Options::default()
                },
                None,
            ),
            Err(super::super::Error::Override)
        ));
    }
}
