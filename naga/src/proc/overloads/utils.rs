//! Utilities for constructing static [`List`] overload sets.
//!
//! [`List`]: crate::proc::overloads::list::List

use crate::ir;
use crate::proc::overloads::constructor_set::ConstructorSize;
use crate::proc::overloads::list::StaticRule;

/// All floating-point [`ir::Scalar`]s.
///
/// `F32` must appear before other sizes to represent conversion rank.
pub const FLOAT_SCALARS: [ir::Scalar; 4] = [
    ir::Scalar::ABSTRACT_FLOAT,
    ir::Scalar::F32,
    ir::Scalar::F16,
    ir::Scalar::F64,
];

/// Floating-point [`ir::Scalar`]s omitting abstract types, for #7405.
pub const FLOAT_SCALARS_UNIMPLEMENTED_ABSTRACT: [ir::Scalar; 3] =
    [ir::Scalar::F32, ir::Scalar::F16, ir::Scalar::F64];

/// Scalar and vector constructor sizes.
pub const SCALAR_OR_VECN: [ConstructorSize; 4] = [
    ConstructorSize::Scalar,
    ConstructorSize::Vector(ir::VectorSize::Bi),
    ConstructorSize::Vector(ir::VectorSize::Tri),
    ConstructorSize::Vector(ir::VectorSize::Quad),
];

pub struct RuleBuilder<const N: usize> {
    rules: [StaticRule; N],
    len: usize,
}

impl<const N: usize> RuleBuilder<N> {
    pub const fn new() -> Self {
        Self {
            rules: [StaticRule::DUMMY; N],
            len: 0,
        }
    }

    pub const fn push(&mut self, rule: StaticRule) {
        self.rules[self.len] = rule;
        self.len += 1;
    }

    pub const fn finish(self) -> [StaticRule; N] {
        assert!(self.len == N);
        self.rules
    }
}
