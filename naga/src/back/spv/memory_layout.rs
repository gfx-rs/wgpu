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
/// Maximum number of [`LayoutPair::Array`] loops peeled inline inside one
/// `*Function` helper (shared across nested dimensions and sibling struct fields)
/// before staging remaining sub-arrays through `Function` temporaries.
const MAX_INLINE_ARRAY_PEELS: usize = 16;
/// Maximum `OpAccessChain` index depth inside one `*Function` helper (`1` root
/// index + at most [`MAX_INLINE_LAYOUT_STEPS`] inline composite steps).
const MAX_POINTER_COPY_DEPTH: usize = MAX_INLINE_LAYOUT_STEPS + 1;
const SATURATED_COPY_STEPS: u8 = (MAX_INLINE_LAYOUT_STEPS + 1) as u8;

/// Return `true` for Naga composite types that may require an undecorated
/// implicit-layout SPIR-V clone (`Constant`/`Pending` arrays and structs; matrices
/// carry layout decorations on their enclosing struct member, and runtime-sized
/// arrays or binding arrays only appear in buffer/handle bindings).
pub(super) const fn type_has_explicit_layout(inner: &crate::TypeInner) -> bool {
    matches!(
        *inner,
        crate::TypeInner::Array {
            size: crate::ArraySize::Constant(_) | crate::ArraySize::Pending(_),
            ..
        } | crate::TypeInner::Struct { .. }
    )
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

impl LayoutPair {
    /// Return `true` when every direct child of `a` and `b` shares the same SPIR-V
    /// type ID (`emit_flat_implicit_struct` aliases the canonical slice in
    /// `LayoutTables::struct_members` iff `is_flat`, whereas non-flat clones append
    /// a distinct slice).
    const fn all_members_identical(self) -> bool {
        match self {
            Self::Array { a_base, b_base, .. } => a_base == b_base,
            Self::Struct {
                a_start, b_start, ..
            } => a_start == b_start,
        }
    }
}

#[derive(Clone, Copy, Debug)]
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
        is_flat: bool,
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

#[derive(Clone, Copy, Debug)]
struct LayoutTypeEntry {
    kind: LayoutType,
    /// Undecorated implicit-layout SPIR-V clone ID for canonical composites, `0` when
    /// not yet materialized, or equal to the map key when the entry is itself an implicit clone.
    implicit: Word,
}

const _: () = assert!(size_of::<LayoutTypeEntry>() <= 16);

#[derive(Clone, Copy, Debug)]
enum LayoutConstant {
    Null,
    Composite { start: u32, len: u32 },
}

/// Per-module implicit-layout type/constant tables and reusable operand scratch space.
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
    /// `(start, len)` ranges inside `Writer::debugs` covering `OpMemberName`/`OpName` (`DEBUG` only).
    debug_struct_ranges: crate::FastHashMap<Word, (u32, u32)>,
    pending_types: Vec<(Word, u32)>,
    pending_constants: Vec<(Word, Word, Word, u32)>,
    pending_conversions: Vec<(Word, Word, bool)>,
    scratch: Vec<Word>,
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
            debug_struct_ranges: self.debug_struct_ranges.reclaim(),
            pending_types: self.pending_types.reclaim(),
            pending_constants: self.pending_constants.reclaim(),
            pending_conversions: self.pending_conversions.reclaim(),
            scratch: self.scratch.reclaim(),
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
            let mut is_flat = true;
            let mut contains_array = false;
            let mut copy_steps = members.len().min(usize::from(SATURATED_COPY_STEPS)) as u8;
            for &member in members {
                if let Some(&member_entry) = self.types.get(&member) {
                    is_flat = false;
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
                        is_flat,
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

    pub(super) fn record_struct_debug_range(&mut self, id: Word, start: u32, len: u32) {
        if self.enabled && len > 0 {
            self.debug_struct_ranges.insert(id, (start, len));
        }
    }

    fn lookup_implicit(&self, ty: Word) -> Word {
        match self.types.get(&ty) {
            Some(entry) => {
                debug_assert_ne!(entry.implicit, 0);
                entry.implicit
            }
            None => ty,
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

    const fn initial_struct_budget(member_count: u32) -> usize {
        MAX_INLINE_LAYOUT_STEPS.saturating_sub(member_count as usize)
    }

    /// Return `Some((peeled_arrays, sub_source, sub_target))` when child pair `(a, b)`
    /// exceeds the remaining per-helper `inline_budget` and must delegate to a cached
    /// sub-helper after peeling up to `peel_budget` nested array loops inline.
    ///
    /// Leaf pairs (`a == b`) consume `0` extra steps, composite pairs within `inline_budget`
    /// consume `copy_steps`, peeled array loops each consume `1` step from both `peel_budget`
    /// and `inline_budget` (inlining completely when peeling reaches `a == b`), and a
    /// delegated sub-helper call consumes `1` final step from `inline_budget`.
    ///
    /// [`Writer::get_layout_conversion_function`] and [`Writer::write_layout_conversion_function`]
    /// must pass identical initial budgets and visit pairs in identical order so scheduled
    /// sub-helpers match emitted calls in lockstep.
    fn plan_delegation(
        &self,
        mut a: Word,
        mut b: Word,
        inline_budget: &mut usize,
        peel_budget: &mut usize,
    ) -> Option<(usize, Word, Word)> {
        if a == b {
            return None;
        }
        let steps = usize::from(self.types[&a].kind.copy_steps());
        if steps <= *inline_budget {
            *inline_budget -= steps;
            return None;
        }
        let mut peeled = 0;
        while *peel_budget > 0 {
            let LayoutPair::Array { a_base, b_base, .. } = self.composite_pair(a, b) else {
                break;
            };
            *peel_budget -= 1;
            *inline_budget = inline_budget.saturating_sub(1);
            peeled += 1;
            a = a_base;
            b = b_base;
            if a == b {
                return None;
            }
        }
        *inline_budget = inline_budget.saturating_sub(1);
        debug_assert_ne!(a, b);
        Some((peeled, a, b))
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

    /// Return `true` when `fun` declares an explicit-layout `LocalVariable` or spills a
    /// dynamically indexed value `Array` into `Function::spilled_composites` (`Known`
    /// indices use `OpCompositeExtract` without spilling, and matrices carry no layout
    /// decorations of their own).
    fn function_needs_implicit_local(
        ir_module: &crate::Module,
        fun: &crate::Function,
        info: &crate::valid::FunctionInfo,
        has_sized_array: bool,
    ) -> bool {
        fun.local_variables
            .iter()
            .any(|(_, var)| type_has_explicit_layout(&ir_module.types[var.ty].inner))
            || (has_sized_array
                && fun.expressions.iter().any(|(_, expr)| match *expr {
                    crate::Expression::Access { base, index } => {
                        matches!(
                            *info[base].ty.inner_with(&ir_module.types),
                            crate::TypeInner::Array { .. }
                        ) && matches!(
                            crate::proc::index::GuardedIndex::from_expression(
                                index,
                                &fun.expressions,
                                ir_module,
                            ),
                            crate::proc::index::GuardedIndex::Expression(_)
                        )
                    }
                    _ => false,
                }))
    }

    /// Enable composite layout tables only when `ir_module` (scoped to `ep_index` when
    /// compiling a single entry point) can materialize an implicit-layout composite type,
    /// keeping unaffected shaders and entry points allocation-free.
    pub(super) fn init_layout_tables(
        &mut self,
        ir_module: &crate::Module,
        mod_info: &crate::valid::ModuleInfo,
        ep_index: Option<usize>,
        has_ray_query: bool,
    ) {
        let ep_info = ep_index.map(|index| mod_info.get_entry_point(index));
        if ir_module.global_variables.iter().any(|(handle, var)| {
            ep_info.is_none_or(|info| !info[handle].is_empty())
                && self.uses_implicit_layout(super::helpers::map_storage_class(var.space))
                && type_has_explicit_layout(&ir_module.types[var.ty].inner)
        }) {
            self.layout.enabled = true;
            return;
        }

        // `Writer::write_logical_layout` unconditionally emits every `ir_module.types` entry
        // (via `write_type_declaration_arena`), including `OpTypePointer` declarations from
        // standalone types and uncalled or entry-point-incompatible function signatures.
        let mut has_explicit_type = false;
        let mut has_sized_array = false;
        for (_, ty) in ir_module.types.iter() {
            match ty.inner {
                crate::TypeInner::Pointer { base, space }
                    if self.uses_implicit_layout(super::helpers::map_storage_class(space))
                        && type_has_explicit_layout(&ir_module.types[base].inner) =>
                {
                    self.layout.enabled = true;
                    return;
                }
                crate::TypeInner::Array {
                    size: crate::ArraySize::Constant(_) | crate::ArraySize::Pending(_),
                    ..
                } => {
                    has_explicit_type = true;
                    has_sized_array = true;
                }
                crate::TypeInner::Struct { .. } => {
                    has_explicit_type = true;
                }
                _ => {}
            }
        }

        if !self.uses_implicit_layout(StorageClass::Function) || !has_explicit_type {
            self.layout.enabled = false;
            return;
        }

        // `ray/query.rs` synthesizes `StorageClass::Function` struct and array variables
        // (`RayIntersection`, `array<vec3<f32>, 3>`) directly in SPIR-V outside
        // `fun.local_variables` only when `ray_intersection` or `ray_vertex_return`
        // special types are populated.
        if has_ray_query
            && (ir_module.special_types.ray_intersection.is_some()
                || ir_module.special_types.ray_vertex_return.is_some())
        {
            self.layout.enabled = true;
            return;
        }

        for (h, f) in ir_module.functions.iter() {
            let info = &mod_info[h];
            if ep_info.is_some_and(|ep| {
                !info.available_stages.contains(ep.available_stages)
                    || !ep.dominates_global_use(info)
            }) {
                continue;
            }
            if Self::function_needs_implicit_local(ir_module, f, info, has_sized_array) {
                self.layout.enabled = true;
                return;
            }
        }

        self.layout.enabled = match ep_index {
            Some(index) => Self::function_needs_implicit_local(
                ir_module,
                &ir_module.entry_points[index].function,
                mod_info.get_entry_point(index),
                has_sized_array,
            ),
            None => ir_module.entry_points.iter().enumerate().any(|(i, ep)| {
                Self::function_needs_implicit_local(
                    ir_module,
                    &ep.function,
                    mod_info.get_entry_point(i),
                    has_sized_array,
                )
            }),
        };
    }

    fn clone_struct_debug_names(&mut self, source: Word, target: Word) {
        if !self.flags.contains(super::WriterFlags::DEBUG) {
            return;
        }
        let Some(&(dbg_start, dbg_len)) = self.layout.debug_struct_ranges.get(&source) else {
            return;
        };
        let start = dbg_start as usize;
        let new_start = self.debugs.len();
        self.debugs
            .extend_from_within(start..start + dbg_len as usize);
        for inst in &mut self.debugs[new_start..] {
            debug_assert_eq!(inst.operands[0], source);
            inst.operands[0] = target;
        }
    }

    fn emit_flat_implicit_struct(
        &mut self,
        source: Word,
        kind: LayoutType,
        start: u32,
        len: u32,
    ) -> Word {
        let target = self.id_gen.next();
        let range = start as usize..start as usize + len as usize;
        Instruction::type_struct(target, &self.layout.struct_members[range])
            .to_words(&mut self.logical_layout.declarations);
        self.layout.types.insert(
            target,
            LayoutTypeEntry {
                kind,
                implicit: target,
            },
        );
        self.layout.types.get_mut(&source).unwrap().implicit = target;
        self.clone_struct_debug_names(source, target);
        target
    }

    fn emit_implicit_array(
        &mut self,
        source: Word,
        implicit_base: Word,
        length: Word,
        copy_steps: u8,
    ) -> Word {
        let target = self.id_gen.next();
        debug_assert_ne!(source, target);
        debug_assert_ne!(target, 0);
        Instruction::type_array(target, implicit_base, length)
            .to_words(&mut self.logical_layout.declarations);
        self.layout.types.insert(
            target,
            LayoutTypeEntry {
                kind: LayoutType::Array {
                    base: implicit_base,
                    length,
                    copy_steps,
                },
                implicit: target,
            },
        );
        self.layout.types.get_mut(&source).unwrap().implicit = target;
        target
    }

    fn try_emit_implicit_array(
        &mut self,
        source: Word,
        base: Word,
        length: Word,
        copy_steps: u8,
    ) -> Option<Word> {
        let implicit_base = match self.layout.types.get(&base) {
            None => base,
            Some(base_entry) if base_entry.implicit != 0 => base_entry.implicit,
            Some(_) => return None,
        };
        Some(self.emit_implicit_array(source, implicit_base, length, copy_steps))
    }

    pub(super) fn get_implicit_layout_type_id(&mut self, canonical: Word) -> Word {
        let Some(&entry) = self.layout.types.get(&canonical) else {
            return canonical;
        };
        if entry.implicit != 0 {
            return entry.implicit;
        }
        match entry.kind {
            LayoutType::Array {
                base,
                length,
                copy_steps,
            } => {
                if let Some(target) =
                    self.try_emit_implicit_array(canonical, base, length, copy_steps)
                {
                    return target;
                }
            }
            LayoutType::Struct {
                start,
                len,
                is_flat: true,
                ..
            } => {
                return self.emit_flat_implicit_struct(canonical, entry.kind, start, len);
            }
            LayoutType::Struct { is_flat: false, .. } => {}
        }
        let mut pending = core::mem::take(&mut self.layout.pending_types);
        pending.push((canonical, 0));
        while let Some((source, next_child)) = pending.pop() {
            let entry = self.layout.types[&source];
            debug_assert_eq!(entry.implicit, 0);
            match entry.kind {
                LayoutType::Array {
                    base,
                    length,
                    copy_steps,
                } => {
                    if self
                        .try_emit_implicit_array(source, base, length, copy_steps)
                        .is_none()
                    {
                        debug_assert_eq!(next_child, 0);
                        pending.push((source, 1));
                        pending.push((base, 0));
                    }
                }
                LayoutType::Struct {
                    is_flat: true,
                    start,
                    len,
                    ..
                } => {
                    self.emit_flat_implicit_struct(source, entry.kind, start, len);
                }
                LayoutType::Struct {
                    is_flat: false,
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
                        pending.push((member, 0));
                        continue;
                    }
                    let target = self.id_gen.next();
                    debug_assert_ne!(source, target);
                    debug_assert_ne!(target, 0);
                    let new_start = self.layout.struct_members.len() as u32;
                    self.layout.struct_members.reserve(len as usize);
                    for i in 0..len as usize {
                        let member = self.layout.struct_members[start as usize + i];
                        let implicit_member = self.layout.lookup_implicit(member);
                        self.layout.struct_members.push(implicit_member);
                    }
                    Instruction::type_struct(
                        target,
                        &self.layout.struct_members[new_start as usize..],
                    )
                    .to_words(&mut self.logical_layout.declarations);
                    self.layout.types.insert(
                        target,
                        LayoutTypeEntry {
                            kind: LayoutType::Struct {
                                start: new_start,
                                len,
                                is_flat: false,
                                contains_array,
                                copy_steps,
                            },
                            implicit: target,
                        },
                    );
                    self.layout.types.get_mut(&source).unwrap().implicit = target;
                    self.clone_struct_debug_names(source, target);
                }
            }
        }
        self.layout.pending_types = pending;
        self.layout.types[&canonical].implicit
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
        debug_assert_eq!(self.layout.types[&source_ty].implicit, target_ty);
        let LayoutConstant::Composite {
            start: root_start,
            len: root_len,
        } = root
        else {
            return self.get_constant_null(target_ty);
        };
        if let Some(&result) = self.layout.constant_conversions.get(&(target_ty, id)) {
            return result;
        }
        if self
            .layout
            .composite_pair(source_ty, target_ty)
            .all_members_identical()
        {
            let result = self.id_gen.next();
            let constituents =
                &self.layout.constant_constituents[root_start as usize..][..root_len as usize];
            Instruction::constant_composite(target_ty, result, constituents)
                .to_words(&mut self.logical_layout.declarations);
            self.layout
                .constant_conversions
                .insert((target_ty, id), result);
            return result;
        }
        let mut pending = core::mem::take(&mut self.layout.pending_constants);
        let mut scratch = core::mem::take(&mut self.layout.scratch);
        let mut last_result = 0;
        pending.push((source_ty, target_ty, id, 0));
        while let Some((source, target, value, next_index)) = pending.pop() {
            debug_assert_ne!(source, target);
            debug_assert!(!self
                .layout
                .constant_conversions
                .contains_key(&(target, value)));
            match self.layout.constants[&value] {
                LayoutConstant::Null => {
                    let converted = self.get_constant_null(target);
                    self.layout
                        .constant_conversions
                        .insert((target, value), converted);
                    last_result = converted;
                }
                LayoutConstant::Composite {
                    start: val_start,
                    len: val_len,
                } => {
                    let pair = self.layout.composite_pair(source, target);
                    let all_identical = pair.all_members_identical();
                    let constituents = &self.layout.constant_constituents[val_start as usize..]
                        [..val_len as usize];
                    if !all_identical {
                        if let Some((idx, a, b, child)) = constituents
                            .iter()
                            .enumerate()
                            .skip(next_index as usize)
                            .find_map(|(i, &child)| {
                                let (a, b) = self.layout.pair_member_at(pair, i);
                                (a != b
                                    && !self.layout.constant_conversions.contains_key(&(b, child)))
                                .then_some((i + 1, a, b, child))
                            })
                        {
                            pending.push((source, target, value, idx as u32));
                            pending.push((a, b, child, 0));
                            continue;
                        }
                    }
                    let result = self.id_gen.next();
                    if all_identical {
                        Instruction::constant_composite(target, result, constituents)
                            .to_words(&mut self.logical_layout.declarations);
                    } else {
                        let layout = &self.layout;
                        scratch.clear();
                        scratch.extend(constituents.iter().enumerate().map(|(i, &child)| {
                            let (a, b) = layout.pair_member_at(pair, i);
                            if a == b {
                                child
                            } else {
                                layout.constant_conversions[&(b, child)]
                            }
                        }));
                        Instruction::constant_composite(target, result, &scratch)
                            .to_words(&mut self.logical_layout.declarations);
                    }
                    self.layout
                        .constant_conversions
                        .insert((target, value), result);
                    last_result = result;
                }
            }
        }
        scratch.clear();
        self.layout.pending_constants = pending;
        self.layout.scratch = scratch;
        debug_assert_eq!(
            self.layout.constant_conversions[&(target_ty, id)],
            last_result
        );
        last_result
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
                // On SPIR-V 1.0–1.4, Vulkan still permits explicit-layout `Function`
                // temporaries, so oversized array-free structs use `*Function` helpers to
                // avoid Adreno's `OpCopyLogical` struct bug (cf. Blender commit 590275e171);
                // SPIR-V 1.5+ forbids explicit-layout `Function` variables
                // (`VUID-StandaloneSpirv-None-10684`).
                0x10500
            }
            _ => 0x10400,
        };
        if self.physical_layout.version >= min_copy_logical {
            self.write_copy_logical(source_ty, target_ty, id, &mut block.body)
        } else {
            self.write_pointer_helper_call(source_ty, target_ty, id, function, &mut block.body)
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
        debug_assert_ne!(source_ty, target_ty);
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

    /// Emit `OpCopyLogical` when `source_ty != target_ty` (caller must target SPIR-V 1.4+).
    pub(super) fn write_copy_logical(
        &mut self,
        source_ty: Word,
        target_ty: Word,
        id: Word,
        body: &mut Vec<Instruction>,
    ) -> Word {
        if source_ty == target_ty {
            return id;
        }
        debug_assert!(self.physical_layout.version >= 0x10400);
        let result = self.id_gen.next();
        body.push(Instruction::unary(Op::CopyLogical, target_ty, result, id));
        result
    }

    // Only called on SPIR-V 1.0–1.4, where Vulkan still allows explicit-layout
    // `Function` temporaries (`layout_temporaries`) for either side of the copy.
    fn write_pointer_helper_call(
        &mut self,
        source_ty: Word,
        target_ty: Word,
        id: Word,
        function: &mut Function,
        body: &mut Vec<Instruction>,
    ) -> Word {
        debug_assert_ne!(source_ty, target_ty);
        let helper = self.get_layout_conversion_function(source_ty, target_ty);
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
        let mut pending = core::mem::take(&mut self.layout.pending_conversions);
        pending.push((source_ty, target_ty, false));
        while let Some((source, target, ready)) = pending.pop() {
            debug_assert_ne!(source, target);
            if self.layout.conversions.contains_key(&(source, target)) {
                continue;
            }
            if !ready {
                pending.push((source, target, true));
                let mut peel_budget = MAX_INLINE_ARRAY_PEELS;
                match self.layout.composite_pair(source, target) {
                    LayoutPair::Array { a_base, b_base, .. } => {
                        let mut inline_budget = MAX_INLINE_LAYOUT_STEPS;
                        if let Some((_, sub_src, sub_dst)) = self.layout.plan_delegation(
                            a_base,
                            b_base,
                            &mut inline_budget,
                            &mut peel_budget,
                        ) {
                            pending.push((sub_src, sub_dst, false));
                        }
                    }
                    LayoutPair::Struct {
                        a_start,
                        b_start,
                        len,
                    } => {
                        let mut inline_budget = LayoutTables::initial_struct_budget(len);
                        for i in 0..len as usize {
                            let (a, b) = self.layout.struct_member_pair(a_start, b_start, len, i);
                            if let Some((_, sub_src, sub_dst)) = self.layout.plan_delegation(
                                a,
                                b,
                                &mut inline_budget,
                                &mut peel_budget,
                            ) {
                                pending.push((sub_src, sub_dst, false));
                            }
                        }
                    }
                }
            } else {
                self.write_layout_conversion_function(source, target);
            }
        }
        self.layout.pending_conversions = pending;
        self.layout.conversions[&(source_ty, target_ty)]
    }

    fn write_layout_conversion_function(&mut self, source_ty: Word, target_ty: Word) {
        let function_id = self.id_gen.next();
        self.layout
            .conversions
            .insert((source_ty, target_ty), function_id);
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
                },
                FunctionArgument {
                    instruction: Instruction::function_parameter(dst_ptr_ty, dst_ptr),
                    handle_id: 0,
                },
            ],
            ..Default::default()
        };
        let mut block = Block::new(self.id_gen.next());
        let mut peel_budget = MAX_INLINE_ARRAY_PEELS;
        let mut ctx = PointerCopyCtx {
            src_ptr,
            dst_ptr,
            indices: ArrayVec::new(),
            loop_vars: ArrayVec::new(),
            loop_depth: 0,
            function: &mut function,
            block: &mut block,
        };

        match self.layout.composite_pair(source_ty, target_ty) {
            LayoutPair::Array {
                a_base,
                b_base,
                length,
            } => {
                let mut inline_budget = MAX_INLINE_LAYOUT_STEPS;
                let delegation = self
                    .layout
                    .plan_delegation(a_base, b_base, &mut inline_budget, &mut peel_budget)
                    .map(|(peeled, _, _)| peeled);
                self.write_pointer_array_loop(a_base, b_base, length, delegation, &mut ctx);
            }
            LayoutPair::Struct {
                a_start,
                b_start,
                len,
            } => {
                let mut inline_budget = LayoutTables::initial_struct_budget(len);
                for index in 0..len as usize {
                    let (a, b) = self.layout.struct_member_pair(a_start, b_start, len, index);
                    let delegation = self
                        .layout
                        .plan_delegation(a, b, &mut inline_budget, &mut peel_budget)
                        .map(|(peeled, _, _)| peeled);
                    let member_idx = self.get_index_constant(index as u32);
                    ctx.indices.push(member_idx);
                    self.write_pointer_copy(a, b, delegation, &mut ctx);
                    ctx.indices.pop();
                }
            }
        }

        drop(ctx);
        function.consume(block, Instruction::return_void());
        function.to_words(&mut self.logical_layout.function_definitions);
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
        debug_assert!(self
            .layout
            .conversions
            .contains_key(&(source_ty, target_ty)));
        let converted = self.write_pointer_helper_call(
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
        elem_delegation: Option<usize>,
        ctx: &mut PointerCopyCtx<'_>,
    ) {
        let zero = self.get_index_constant(0);
        let one = self.get_index_constant(1);
        let u32_ty = self.get_u32_type_id();
        let bool_ty = self.get_bool_type_id();
        let loop_var = if let Some(&var_id) = ctx.loop_vars.get(ctx.loop_depth) {
            var_id
        } else {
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
            ctx.loop_vars.push(var_id);
            var_id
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
        self.write_pointer_copy(elem_source_ty, elem_target_ty, elem_delegation, ctx);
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

    // Recursion depth <= MAX_INLINE_LAYOUT_STEPS (64), gated by `plan_delegation`.
    fn write_pointer_copy(
        &mut self,
        source_ty: Word,
        target_ty: Word,
        delegation: Option<usize>,
        ctx: &mut PointerCopyCtx<'_>,
    ) {
        match delegation {
            Some(0) => {
                debug_assert_ne!(source_ty, target_ty);
                self.write_delegated_pointer_copy(source_ty, target_ty, ctx);
            }
            Some(peeled_arrays) => {
                let LayoutPair::Array {
                    a_base,
                    b_base,
                    length,
                } = self.layout.composite_pair(source_ty, target_ty)
                else {
                    unreachable!("peeled_arrays > 0 implies LayoutPair::Array");
                };
                self.write_pointer_array_loop(a_base, b_base, length, Some(peeled_arrays - 1), ctx);
            }
            None if source_ty == target_ty => {
                self.write_leaf_pointer_copy(source_ty, ctx);
            }
            None => match self.layout.composite_pair(source_ty, target_ty) {
                LayoutPair::Array {
                    a_base,
                    b_base,
                    length,
                } => {
                    self.write_pointer_array_loop(a_base, b_base, length, None, ctx);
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
                        self.write_pointer_copy(a, b, None, ctx);
                        ctx.indices.pop();
                    }
                }
            },
        }
    }
}

struct PointerCopyCtx<'a> {
    src_ptr: Word,
    dst_ptr: Word,
    indices: ArrayVec<Word, MAX_POINTER_COPY_DEPTH>,
    loop_vars: ArrayVec<Word, MAX_POINTER_COPY_DEPTH>,
    loop_depth: usize,
    function: &'a mut Function,
    block: &'a mut Block,
}

#[cfg(all(test, feature = "wgsl-in"))]
mod tests {
    use alloc::{format, string::String, vec::Vec};

    use super::super::{Options, PipelineOptions, Writer};
    use crate::valid::{Capabilities, ValidationFlags, Validator};

    fn compile_with_writer(
        src: &str,
        lang_version: (u8, u8),
        pipeline_options: Option<&PipelineOptions>,
    ) -> Writer {
        let raw_mod = crate::front::wgsl::parse_str(src).unwrap();
        let raw_info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&raw_mod)
            .unwrap();
        let overridden;
        let (module, info) = if raw_mod.overrides.is_empty() {
            (&raw_mod, &raw_info)
        } else {
            overridden = crate::back::pipeline_constants::process_overrides(
                &raw_mod,
                &raw_info,
                pipeline_options.map(|o| (o.shader_stage, o.entry_point.as_str())),
                &Default::default(),
            )
            .unwrap();
            (overridden.0.as_ref(), overridden.1.as_ref())
        };
        let mut writer = Writer::new(&Options {
            lang_version,
            ..Options::default()
        })
        .unwrap();
        let mut words = Vec::new();
        writer
            .write(module, info, pipeline_options, &None, &mut words)
            .unwrap();
        writer
    }

    #[test]
    fn layout_tables_skip_modules_without_implicit_composites() {
        let buffer_only = "
            struct Buf { @align(32) v: vec4<f32>, arr: array<vec4<f32>, 4>, tail: vec2<f32> }
            const C: Buf = Buf(
                vec4<f32>(1.0),
                array<vec4<f32>, 4>(vec4<f32>(1.0), vec4<f32>(2.0), vec4<f32>(3.0), vec4<f32>(4.0)),
                vec2<f32>(2.0),
            );
            @group(0) @binding(0) var<storage, read_write> b: Buf;
            @group(0) @binding(1) var<storage, read> rt: array<vec4<f32>>;
            var<workgroup> wg_scalar: u32;
            var<private> priv_vec: vec4<f32>;
            @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i: u32) {
                var local_scalar: u32 = wg_scalar;
                let const_arr = array<f32, 4>(1.0, 2.0, 3.0, 4.0);
                b = C;
                b.v.x += f32(local_scalar) + priv_vec.x + b.arr[i].x + rt[i].x + const_arr[2];
            }
        ";
        for version in [(1, 0), (1, 4), (1, 5)] {
            let w = compile_with_writer(buffer_only, version, None);
            assert!(!w.layout.enabled, "unexpected layout tables on {version:?}");
            assert!(w.layout.types.is_empty());
            assert!(w.layout.constants.is_empty());
        }

        for (label, wgsl) in [
            (
                "private_only",
                "struct S { @size(16) a: u32, b: u32 }
                 var<private> p: S;
                 @compute @workgroup_size(1) fn main() { p.a = p.b; }",
            ),
            (
                "local_only",
                "struct S { @size(16) a: u32, b: u32 }
                 @group(0) @binding(0) var<storage, read_write> out: u32;
                 @compute @workgroup_size(1) fn main() { var s: S = S(1u, 2u); out = s.a + s.b; }",
            ),
            (
                "value_array_spill",
                "fn pick(i: u32) -> u32 { let arr = array<u32, 4>(1u, 2u, 3u, 4u); return arr[i]; }
                 @group(0) @binding(0) var<storage, read_write> out: u32;
                 @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i: u32) { out = pick(i); }",
            ),
            (
                "uncalled_ptr_helper",
                "struct S { @size(16) a: u32, b: u32 }
                 fn uncalled_ptr(p: ptr<private, S>, f: ptr<function, S>) -> u32 {
                     return (*p).a + (*f).b;
                 }
                 @compute @workgroup_size(1) fn main() {}",
            ),
            (
                "pending_array_param_spill",
                "enable wgpu_ray_tracing_pipeline;
                 override N: u32 = 4u;
                 var<ray_payload> rp: array<u32, N>;
                 @group(0) @binding(0) var<storage, read_write> out: u32;
                 fn pick(a: array<u32, N>, i: u32) -> u32 { return a[i]; }
                 @ray_generation fn main(@builtin(ray_invocation_id) id: vec3<u32>) { out = pick(rp, id.x); }",
            ),
        ] {
            let w14 = compile_with_writer(wgsl, (1, 4), None);
            assert!(!w14.layout.enabled, "{label} should be disabled on 1.4");
            let w15 = compile_with_writer(wgsl, (1, 5), None);
            assert!(w15.layout.enabled, "{label} should be enabled on 1.5");
            if matches!(label, "local_only" | "value_array_spill") {
                assert_eq!(w15.layout.constant_conversions.len(), 1);
                assert_eq!(w15.layout.pending_types.capacity(), 0);
                assert_eq!(w15.layout.pending_constants.capacity(), 0);
                assert_eq!(w15.layout.pending_conversions.capacity(), 0);
                assert_eq!(w15.layout.scratch.capacity(), 0);
            }
        }

        let multi_ep = "
            struct S { @size(16) a: u32, b: u32 }
            @group(0) @binding(0) var<storage, read> buf_scalar: u32;
            var<workgroup> wg: S;
            fn cs_helper() -> u32 { workgroupBarrier(); var local_s: S = S(1u, 2u); return local_s.a + local_s.b; }
            fn buf_helper() -> u32 { var local_s: S = S(1u, 2u); return buf_scalar + local_s.a + local_s.b; }
            @compute @workgroup_size(1) fn cs_main() { wg.a = cs_helper(); }
            @compute @workgroup_size(1) fn cs_helper_only(@builtin(local_invocation_index) i: u32) {
                if i == 99u { _ = cs_helper() + buf_helper(); }
            }
            @vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
            @vertex fn vs_local_only() -> @builtin(position) vec4<f32> {
                var local_s: S = S(1u, 2u);
                return vec4<f32>(f32(local_s.a + local_s.b));
            }
        ";
        let vs_opts = PipelineOptions {
            shader_stage: crate::ShaderStage::Vertex,
            entry_point: "vs_main".into(),
        };
        let vs_local_opts = PipelineOptions {
            shader_stage: crate::ShaderStage::Vertex,
            entry_point: "vs_local_only".into(),
        };
        let cs_opts = PipelineOptions {
            shader_stage: crate::ShaderStage::Compute,
            entry_point: "cs_main".into(),
        };
        let cs_helper_opts = PipelineOptions {
            shader_stage: crate::ShaderStage::Compute,
            entry_point: "cs_helper_only".into(),
        };
        for version in [(1, 0), (1, 5)] {
            let w_vs = compile_with_writer(multi_ep, version, Some(&vs_opts));
            assert!(!w_vs.layout.enabled, "vs_main should skip layout tables");
            assert!(w_vs.layout.types.is_empty());
            let w_cs = compile_with_writer(multi_ep, version, Some(&cs_opts));
            assert!(w_cs.layout.enabled, "cs_main should enable layout tables");
        }
        assert!(
            !compile_with_writer(multi_ep, (1, 4), Some(&vs_local_opts))
                .layout
                .enabled
        );
        assert!(
            compile_with_writer(multi_ep, (1, 5), Some(&vs_local_opts))
                .layout
                .enabled
        );
        assert!(
            !compile_with_writer(multi_ep, (1, 4), Some(&cs_helper_opts))
                .layout
                .enabled
        );
        assert!(
            compile_with_writer(multi_ep, (1, 5), Some(&cs_helper_opts))
                .layout
                .enabled
        );

        let override_wg_array = "
            override N: u32 = 4u;
            var<workgroup> wg_ov: array<u32, N>;
            @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i: u32) {
                if i < 4u { wg_ov[i] = i; }
            }
        ";
        assert!(
            compile_with_writer(override_wg_array, (1, 0), None)
                .layout
                .enabled
        );
        let w_ov_15 = compile_with_writer(override_wg_array, (1, 5), None);
        assert!(w_ov_15.layout.enabled);
        assert!(
            w_ov_15.layout.constants.is_empty(),
            "implicit OpConstantNull zero-init must not allocate LayoutTables::constants"
        );

        let null_store_only = "
            struct S { @size(16) a: u32, b: u32 }
            var<workgroup> wg_s: S;
            @compute @workgroup_size(1) fn main() { wg_s = S(); }
        ";
        let w_null = compile_with_writer(null_store_only, (1, 5), None);
        assert!(w_null.layout.enabled);
        assert_eq!(w_null.layout.constants.len(), 1);
        assert!(
            w_null.layout.constant_conversions.is_empty(),
            "top-level LayoutConstant::Null conversion must not allocate constant_conversions"
        );

        // Resolved `override` index in `Expression::Access` on a runtime value array is
        // `GuardedIndex::Known` and does not spill to `Function` memory on SPIR-V 1.5+.
        let resolved_override_idx = "
            override K: u32 = 1u;
            @group(0) @binding(0) var<storage, read_write> out: u32;
            @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i: u32) {
                let arr = array<u32, 2>(i, 20u);
                out = arr[K];
            }
        ";
        assert!(
            !compile_with_writer(resolved_override_idx, (1, 5), None)
                .layout
                .enabled,
            "resolved override Expression::Access must not enable layout tables on 1.5"
        );

        // Ray-query shaders without `GetIntersection`/`GetVertexPositions` and hit-object
        // `hitObjectGetIntersection` (which constructs `RayIntersection` by SSA value without
        // a `StorageClass::Function` `OpVariable`) skip layout tables.
        let rq_proceed_only = "
            enable wgpu_ray_query;
            @group(0) @binding(0) var acc: acceleration_structure;
            @group(0) @binding(1) var<storage, read_write> out: u32;
            @compute @workgroup_size(1) fn main() {
                var rq: ray_query;
                rayQueryInitialize(&rq, acc, RayDesc(0u, 0xffu, 0.0, 100.0, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0)));
                out = select(0u, 1u, rayQueryProceed(&rq));
            }
        ";
        let ho_with_intersection = "
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;
            @group(0) @binding(0) var<storage, read_write> out: u32;
            @ray_generation fn main() {
                var ho: hit_object;
                let hit = hitObjectGetIntersection(&ho);
                out = hit.kind;
            }
        ";
        let rq_with_intersection = "
            enable wgpu_ray_query;
            @group(0) @binding(0) var acc: acceleration_structure;
            @group(0) @binding(1) var<storage, read_write> out: u32;
            @compute @workgroup_size(1) fn main() {
                var rq: ray_query;
                rayQueryInitialize(&rq, acc, RayDesc(0u, 0xffu, 0.0, 100.0, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0)));
                let hit = rayQueryGetCommittedIntersection(&rq);
                out = hit.kind;
            }
        ";
        assert!(
            !compile_with_writer(rq_proceed_only, (1, 5), None)
                .layout
                .enabled
        );
        assert!(
            !compile_with_writer(ho_with_intersection, (1, 5), None)
                .layout
                .enabled
        );
        let rq_with_vertex_return = "
            enable wgpu_ray_query;
            enable wgpu_ray_query_vertex_return;
            @group(0) @binding(0) var acc: acceleration_structure<vertex_return>;
            @group(0) @binding(1) var<storage, read_write> out: vec3<f32>;
            @compute @workgroup_size(1) fn main() {
                var rq: ray_query<vertex_return>;
                rayQueryInitialize(&rq, acc, RayDesc(0u, 0xffu, 0.0, 100.0, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0)));
                let verts = getCommittedHitVertexPositions(&rq);
                out = verts[0];
            }
        ";
        assert!(
            compile_with_writer(rq_with_intersection, (1, 5), None)
                .layout
                .enabled
        );
        assert!(
            compile_with_writer(rq_with_vertex_return, (1, 5), None)
                .layout
                .enabled
        );

        let scalar_task_payload = "
            enable wgpu_mesh_shader;
            var<task_payload> payload: u32;
            @task @payload(payload) @workgroup_size(1)
            fn ts_main() -> @builtin(mesh_task_size) vec3<u32> {
                payload = 1u;
                return vec3<u32>(1u, 1u, 1u);
            }
        ";
        let composite_task_payload = "
            enable wgpu_mesh_shader;
            struct Payload { @size(16) count: u32, values: array<u32, 2> }
            var<task_payload> payload: Payload;
            @task @payload(payload) @workgroup_size(1)
            fn ts_main() -> @builtin(mesh_task_size) vec3<u32> {
                payload.count = 2u;
                payload.values[0] = 7u;
                return vec3<u32>(1u, 1u, 1u);
            }
        ";
        for version in [(1, 4), (1, 5)] {
            assert!(
                !compile_with_writer(scalar_task_payload, version, None)
                    .layout
                    .enabled
            );
            assert!(
                compile_with_writer(composite_task_payload, version, None)
                    .layout
                    .enabled
            );
        }
    }

    #[test]
    fn struct_meta_tracks_array_containment_and_step_budgets() {
        use core::fmt::Write as _;

        let nested_array = "
            struct Inner { @size(16) a: u32, vals: array<u32, 2> }
            struct Outer { tag: u32, inner: Inner }
            @group(0) @binding(0) var<storage, read> input: Outer;
            var<workgroup> scratch: Outer;
            @compute @workgroup_size(1) fn main() { scratch = input; }
        ";
        let w_nested = compile_with_writer(nested_array, (1, 3), None);
        assert_eq!(w_nested.layout.conversions.len(), 1);
        let struct_contains_arr: usize = w_nested
            .layout
            .types
            .values()
            .filter(|entry| {
                matches!(
                    entry.kind,
                    super::LayoutType::Struct {
                        contains_array: true,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(struct_contains_arr, 4);

        let build_flat_struct = |fields: usize| {
            let mut members = String::from("    @size(16) f0: u32,\n");
            for i in 1..fields {
                writeln!(members, "    f{i}: u32,").unwrap();
            }
            format!(
                "struct S {{\n{members}}}\n@group(0) @binding(0) var<storage, read> input: S;\nvar<workgroup> scratch: S;\n@compute @workgroup_size(1) fn main() {{ scratch = input; }}"
            )
        };
        let s64 = build_flat_struct(64);
        let s65 = build_flat_struct(65);
        for version in [(1, 0), (1, 4), (1, 5)] {
            assert!(
                compile_with_writer(&s64, version, None)
                    .layout
                    .conversions
                    .is_empty(),
                "64-step struct must inline on {version:?}"
            );
        }
        for version in [(1, 0), (1, 4)] {
            assert_eq!(
                compile_with_writer(&s65, version, None)
                    .layout
                    .conversions
                    .len(),
                1,
                "65-step struct must emit *Function helper on {version:?}"
            );
        }
        assert!(
            compile_with_writer(&s65, (1, 5), None)
                .layout
                .conversions
                .is_empty(),
            "65-step struct must use OpCopyLogical on SPIR-V 1.5+"
        );

        for (arr_count, expected_helpers) in [(2usize, 1usize), (20, 2)] {
            let mut fields = String::new();
            for i in 0..64 {
                let _ = writeln!(fields, "    @size(16) f{i}: u32,");
            }
            for i in 0..arr_count {
                let _ = writeln!(fields, "    a{i}: array<u32, 2>,");
            }
            let wgsl = format!(
                "struct PeelCase {{\n{fields}}}\n@group(0) @binding(0) var<storage, read> input: PeelCase;\nvar<workgroup> scratch: PeelCase;\n@compute @workgroup_size(1) fn main() {{ scratch = input; }}"
            );
            assert_eq!(
                compile_with_writer(&wgsl, (1, 3), None)
                    .layout
                    .conversions
                    .len(),
                expected_helpers,
            );
        }
    }
}
