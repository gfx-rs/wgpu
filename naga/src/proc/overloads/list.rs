//! An [`OverloadSet`] represented as a static slice of rules.
//!
//! [`OverloadSet`]: crate::proc::overloads::OverloadSet

use crate::common::{DiagnosticDebug, ForDebug, ForDebugWithTypes};
use crate::ir;
use crate::proc::overloads::constructor_set::ConstructorSize;
use crate::proc::overloads::one_bits_iter::OneBitsIter;
use crate::proc::overloads::{Conclusion, Rule};
use crate::proc::{GlobalCtx, TypeResolution};

use alloc::vec::Vec;
use core::fmt;

const MAX_ARGUMENTS: usize = 4;

#[derive(Clone, Copy)]
pub(in crate::proc::overloads) struct RuleType {
    pub size: ConstructorSize,
    pub scalar: ir::Scalar,
}

impl RuleType {
    pub const fn new(size: ConstructorSize, scalar: ir::Scalar) -> Self {
        Self { size, scalar }
    }

    pub const fn scalar(scalar: ir::Scalar) -> Self {
        Self::new(ConstructorSize::Scalar, scalar)
    }

    pub const fn vector(size: ir::VectorSize, scalar: ir::Scalar) -> Self {
        Self::new(ConstructorSize::Vector(size), scalar)
    }

    pub const fn matrix(columns: ir::VectorSize, rows: ir::VectorSize, scalar: ir::Scalar) -> Self {
        Self::new(ConstructorSize::Matrix { columns, rows }, scalar)
    }

    pub const fn to_inner(self) -> ir::TypeInner {
        self.size.to_inner(self.scalar)
    }

    pub const fn to_resolution(self) -> TypeResolution {
        TypeResolution::Value(self.to_inner())
    }
}

#[derive(Clone, Copy)]
pub(in crate::proc::overloads) struct StaticRule {
    arguments: [RuleType; MAX_ARGUMENTS],
    arg_count: u8,
    conclusion: RuleType,
}

impl StaticRule {
    pub const DUMMY: Self = Self {
        arguments: [RuleType::scalar(ir::Scalar::F32); MAX_ARGUMENTS],
        arg_count: 0,
        conclusion: RuleType::scalar(ir::Scalar::F32),
    };

    pub const fn new<const N: usize>(args: [RuleType; N], conclusion: RuleType) -> Self {
        assert!(N <= MAX_ARGUMENTS);
        let mut arguments = [RuleType::scalar(ir::Scalar::F32); MAX_ARGUMENTS];
        let mut i = 0;
        while i < N {
            arguments[i] = args[i];
            i += 1;
        }
        Self {
            arguments,
            arg_count: N as u8,
            conclusion,
        }
    }

    pub fn arguments(&self) -> &[RuleType] {
        &self.arguments[..self.arg_count as usize]
    }

    pub fn to_rule(self) -> Rule {
        Rule {
            arguments: self
                .arguments()
                .iter()
                .map(|arg| arg.to_resolution())
                .collect(),
            conclusion: Conclusion::Value(self.conclusion.to_inner()),
        }
    }
}

/// A simple list of overloads.
///
/// Note that this type is not quite as general as it looks, in that
/// the implementation of `most_preferred` doesn't work for arbitrary
/// lists of overloads. See the documentation for [`List::rules`] for
/// details.
#[derive(Clone, Copy)]
pub(in crate::proc::overloads) struct List {
    /// A bitmask of which elements of `rules` are included in the set.
    members: u64,

    /// A list of type rules that are members of the set.
    ///
    /// These must be listed in order such that every rule in the list
    /// is always more preferred than all subsequent rules in the
    /// list. If there is no such arrangement of rules, then you
    /// cannot use `List` to represent the overload set.
    rules: &'static [StaticRule],
}

impl List {
    pub(in crate::proc::overloads) const fn from_rules(rules: &'static [StaticRule]) -> List {
        List {
            members: len_to_full_mask(rules.len()),
            rules,
        }
    }

    fn members(&self) -> impl Iterator<Item = (u64, &StaticRule)> {
        OneBitsIter::new(self.members).map(|mask| {
            let index = mask.trailing_zeros() as usize;
            (mask, &self.rules[index])
        })
    }

    fn filter<F>(&self, mut pred: F) -> List
    where
        F: FnMut(&StaticRule) -> bool,
    {
        let mut filtered_members = 0;
        for (mask, rule) in self.members() {
            if pred(rule) {
                filtered_members |= mask;
            }
        }

        List {
            members: filtered_members,
            rules: self.rules,
        }
    }
}

impl crate::proc::overloads::OverloadSet for List {
    fn is_empty(&self) -> bool {
        self.members == 0
    }

    fn min_arguments(&self) -> usize {
        self.members()
            .fold(None, |best, (_, rule)| {
                // This is different from `max_arguments` because
                // `<Option as PartialOrd>` doesn't work the way we'd like.
                let len = rule.arguments().len();
                Some(match best {
                    Some(best) => core::cmp::max(best, len),
                    None => len,
                })
            })
            .unwrap()
    }

    fn max_arguments(&self) -> usize {
        self.members()
            .fold(None, |n, (_, rule)| {
                core::cmp::max(n, Some(rule.arguments().len()))
            })
            .unwrap()
    }

    fn arg(&self, i: usize, arg_ty: &ir::TypeInner, types: &crate::UniqueArena<ir::Type>) -> Self {
        log::debug!("arg {i} of type {:?}", arg_ty.for_debug(types));
        self.filter(|rule| {
            if log::log_enabled!(log::Level::Debug) {
                log::debug!("    considering rule {:?}", rule.for_debug(types));
                match rule.arguments().get(i) {
                    Some(rule_ty) => {
                        let rule_ty = rule_ty.to_inner();
                        if arg_ty.non_struct_equivalent(&rule_ty, types) {
                            log::debug!("    types are equivalent");
                        } else {
                            match arg_ty.automatically_converts_to(&rule_ty, types) {
                                Some((from, to)) => {
                                    log::debug!(
                                        "    converts automatically from {:?} to {:?}",
                                        from.for_debug(),
                                        to.for_debug()
                                    );
                                }
                                None => {
                                    log::debug!("    no conversion possible");
                                }
                            }
                        }
                    }
                    None => {
                        log::debug!("    argument index {i} out of bounds");
                    }
                }
            }
            rule.arguments().get(i).is_some_and(|rule_ty| {
                let rule_ty = rule_ty.to_inner();
                arg_ty.non_struct_equivalent(&rule_ty, types)
                    || arg_ty.automatically_converts_to(&rule_ty, types).is_some()
            })
        })
    }

    fn concrete_only(self, _types: &crate::UniqueArena<ir::Type>) -> Self {
        self.filter(|rule| {
            rule.arguments()
                .iter()
                .all(|arg_ty| !arg_ty.scalar.is_abstract())
        })
    }

    fn most_preferred(&self) -> Rule {
        // As documented for `Self::rules`, whatever rule is first is
        // the most preferred. `OverloadSet` documents this method to
        // panic if the set is empty.
        let (_, rule) = self.members().next().unwrap();
        rule.to_rule()
    }

    fn overload_list(&self, _gctx: &GlobalCtx<'_>) -> Vec<Rule> {
        self.members().map(|(_, rule)| rule.to_rule()).collect()
    }

    fn allowed_args(&self, i: usize, _gctx: &GlobalCtx<'_>) -> Vec<TypeResolution> {
        self.members()
            .map(|(_, rule)| rule.arguments()[i].to_resolution())
            .collect()
    }

    fn for_debug(&self, types: &crate::UniqueArena<ir::Type>) -> impl fmt::Debug {
        DiagnosticDebug((self, types))
    }
}

const fn len_to_full_mask(n: usize) -> u64 {
    #[expect(
        clippy::allow_attributes,
        reason = "This is a const function, which _sometimes_ gets called, \
            so this lint is _sometimes_ triggered, depending on feature set."
    )]
    #[allow(clippy::panic)]
    if n >= 64 {
        panic!("List::rules can only hold up to 63 rules");
    }

    (1_u64 << n) - 1
}

impl ForDebugWithTypes for &StaticRule {}

impl fmt::Debug for DiagnosticDebug<(&StaticRule, &crate::UniqueArena<ir::Type>)> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (rule, types) = self.0;
        rule.to_rule().for_debug(types).fmt(f)
    }
}

impl ForDebugWithTypes for &List {}

impl fmt::Debug for DiagnosticDebug<(&List, &crate::UniqueArena<ir::Type>)> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (list, types) = self.0;

        f.debug_list()
            .entries(list.members().map(|(_mask, rule)| rule.for_debug(types)))
            .finish()
    }
}
