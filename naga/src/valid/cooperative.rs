use super::FunctionInfo;
use crate::arena::Handle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CooperativeDataPointerError {
    InvalidPointer,
    MissingAccess,
}

/// Check that `pointer` addresses an element of a `storage` or `workgroup` array
/// rooted at a module global variable.
///
/// `SPV_KHR_cooperative_matrix` (§3.42.8) requires the `Pointer` operand to
/// `OpCooperativeMatrixLoadKHR`/`OpCooperativeMatrixStoreKHR` to point into an
/// array when the `Shader` capability is declared, and Vulkan
/// `VUID-StandaloneSpirv-Pointer-08973` (as well as MSL `simdgroup_load`/`store`)
/// restricts its address space to `Storage` or `WorkGroup`.
fn cooperative_pointer_is_array_element(
    expressions: &crate::Arena<crate::Expression>,
    info: &FunctionInfo,
    types: &crate::UniqueArena<crate::Type>,
    pointer: Handle<crate::Expression>,
) -> bool {
    match expressions[pointer] {
        crate::Expression::Access { base, .. } | crate::Expression::AccessIndex { base, .. } => {
            matches!(
                *info[base].ty.inner_with(types),
                crate::TypeInner::Pointer {
                    base: ty,
                    space: crate::AddressSpace::Storage { .. } | crate::AddressSpace::WorkGroup,
                } if matches!(types[ty].inner, crate::TypeInner::Array { .. })
            ) && info[base].assignable_global().is_some()
        }
        _ => false,
    }
}

/// Validate the `data.pointer` operand of a cooperative load or store and return
/// the pointee's element scalar type.
pub(super) fn validate_cooperative_data_pointer(
    expressions: &crate::Arena<crate::Expression>,
    info: &FunctionInfo,
    types: &crate::UniqueArena<crate::Type>,
    pointer: Handle<crate::Expression>,
    pointer_inner: &crate::TypeInner,
    expected_scalar: Option<crate::Scalar>,
    required_access: crate::StorageAccess,
) -> Result<crate::Scalar, CooperativeDataPointerError> {
    // Array element indexing always resolves to `TypeInner::Pointer`, never `ValuePointer`.
    let crate::TypeInner::Pointer { base, space } = *pointer_inner else {
        return Err(CooperativeDataPointerError::InvalidPointer);
    };
    let Some((_, scalar)) = types[base].inner.vector_size_and_scalar() else {
        return Err(CooperativeDataPointerError::InvalidPointer);
    };
    if expected_scalar.is_some_and(|expected| scalar != expected) {
        return Err(CooperativeDataPointerError::InvalidPointer);
    }
    if !cooperative_pointer_is_array_element(expressions, info, types, pointer) {
        return Err(CooperativeDataPointerError::InvalidPointer);
    }
    if !space.access().contains(required_access) {
        return Err(CooperativeDataPointerError::MissingAccess);
    }
    Ok(scalar)
}

/// Check that a cooperative load/store `stride` is a concrete integer scalar and,
/// when statically known, satisfies `SPV_KHR_cooperative_matrix` (Cooperative
/// Matrix Layout table): `>= 0` for loads and `> 0` for stores (a zero store
/// stride aliases overlapping rows).
pub(super) fn cooperative_stride_is_valid(
    gctx: crate::proc::GlobalCtx,
    expressions: &crate::Arena<crate::Expression>,
    info: &FunctionInfo,
    stride: Handle<crate::Expression>,
    store: bool,
) -> bool {
    if !matches!(
        *info[stride].ty.inner_with(gctx.types),
        crate::TypeInner::Scalar(crate::Scalar {
            kind: crate::ScalarKind::Sint | crate::ScalarKind::Uint,
            ..
        })
    ) {
        return false;
    }
    // `validate_module_handles` guarantees constant chains in `global_expressions`
    // are strictly acyclic (`init < handle`), so unwrapping terminates.
    let mut expr_arena = expressions;
    let mut current = stride;
    while let crate::Expression::Constant(c) = expr_arena[current] {
        current = gctx.constants[c].init;
        expr_arena = gctx.global_expressions;
    }
    let Ok(value) = gctx.get_const_val_from::<crate::Literal, _>(current, expr_arena) else {
        return true;
    };
    match value {
        crate::Literal::I16(v) => v >= i16::from(store),
        crate::Literal::I32(v) => v >= i32::from(store),
        crate::Literal::I64(v) => v >= i64::from(store),
        crate::Literal::U16(v) => !store || v != 0,
        crate::Literal::U32(v) => !store || v != 0,
        crate::Literal::U64(v) => !store || v != 0,
        _ => false,
    }
}
