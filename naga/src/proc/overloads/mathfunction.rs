//! Overload sets for [`ir::MathFunction`].

use crate::proc::overloads::any_overload_set::AnyOverloadSet;
use crate::proc::overloads::list::{List, RuleType, StaticRule};
use crate::proc::overloads::regular::regular;
use crate::proc::overloads::utils::{
    RuleBuilder, FLOAT_SCALARS, FLOAT_SCALARS_UNIMPLEMENTED_ABSTRACT, SCALAR_OR_VECN,
};
use crate::proc::overloads::OverloadSet;
use crate::proc::type_methods::{CONCRETE_INT_SCALARS, VECTOR_SIZES};

use crate::ir;

impl ir::MathFunction {
    pub fn overloads(self) -> impl OverloadSet {
        use ir::MathFunction as Mf;

        let set: AnyOverloadSet = match self {
            // Component-wise unary numeric operations
            Mf::Abs => regular!(1, SCALAR|VECN of NUMERIC).into(),
            Mf::Sign => regular!(1, SCALAR|VECN of SIGNED_NUMERIC).into(),

            // Component-wise binary numeric operations
            Mf::Min | Mf::Max => regular!(2, SCALAR|VECN of NUMERIC).into(),

            // Component-wise ternary numeric operations
            Mf::Clamp => regular!(3, SCALAR|VECN of NUMERIC).into(),

            // Component-wise unary floating-point operations
            Mf::Saturate
            | Mf::Ceil
            | Mf::Floor
            | Mf::Round
            | Mf::Fract
            | Mf::Trunc
            | Mf::Sqrt
            | Mf::InverseSqrt => regular!(1, SCALAR|VECN of FLOAT).into(),

            // Component-wise unary floating-point operations without
            // `f64` overloads
            Mf::Sin
            | Mf::Cos
            | Mf::Tan
            | Mf::Asin
            | Mf::Acos
            | Mf::Atan
            | Mf::Sinh
            | Mf::Cosh
            | Mf::Tanh
            | Mf::Asinh
            | Mf::Acosh
            | Mf::Atanh
            | Mf::Radians
            | Mf::Degrees
            | Mf::Exp
            | Mf::Exp2
            | Mf::Log
            | Mf::Log2 => regular!(1, SCALAR|VECN of FLOAT_NOT_F64).into(),

            // Component-wise binary floating-point operations
            Mf::Step => regular!(2, SCALAR|VECN of FLOAT).into(),
            Mf::Atan2 | Mf::Pow => regular!(2, SCALAR|VECN of FLOAT_NOT_F64).into(),

            // Component-wise ternary floating-point operations
            Mf::Fma | Mf::SmoothStep => regular!(3, SCALAR|VECN of FLOAT).into(),

            // Component-wise unary concrete integer operations
            Mf::CountTrailingZeros
            | Mf::CountLeadingZeros
            | Mf::CountOneBits
            | Mf::ReverseBits
            | Mf::FirstTrailingBit
            | Mf::FirstLeadingBit => regular!(1, SCALAR|VECN of CONCRETE_INTEGER).into(),

            // Packing functions
            Mf::Pack4x8snorm | Mf::Pack4x8unorm => regular!(1, VEC4 of F32 -> U32).into(),
            Mf::Pack2x16snorm | Mf::Pack2x16unorm | Mf::Pack2x16float => {
                regular!(1, VEC2 of F32 -> U32).into()
            }
            Mf::Pack4xI8 => regular!(1, VEC4 of I32 -> U32).into(),
            Mf::Pack4xU8 => regular!(1, VEC4 of U32 -> U32).into(),
            Mf::Pack4xI8Clamp => regular!(1, VEC4 of I32 -> U32).into(),
            Mf::Pack4xU8Clamp => regular!(1, VEC4 of U32 -> U32).into(),

            // Unpacking functions
            Mf::Unpack4x8snorm | Mf::Unpack4x8unorm => regular!(1, SCALAR of U32 -> Vec4F).into(),
            Mf::Unpack2x16snorm | Mf::Unpack2x16unorm | Mf::Unpack2x16float => {
                regular!(1, SCALAR of U32 -> Vec2F).into()
            }
            Mf::Unpack4xI8 => regular!(1, SCALAR of U32 -> Vec4I).into(),
            Mf::Unpack4xU8 => regular!(1, SCALAR of U32 -> Vec4U).into(),
            Mf::Dot4I8Packed => regular!(2, SCALAR of U32 -> I32).into(),
            Mf::Dot4U8Packed => regular!(2, SCALAR of U32 -> U32).into(),

            // One-off operations
            Mf::Dot => regular!(2, VECN of NUMERIC -> Scalar).into(),
            Mf::Modf => regular!(1, SCALAR|VECN of FLOAT_ABSTRACT_UNIMPLEMENTED -> Modf).into(),
            Mf::Frexp => regular!(1, SCALAR|VECN of FLOAT_ABSTRACT_UNIMPLEMENTED -> Frexp).into(),
            Mf::Ldexp => LDEXP.into(),
            Mf::Outer => OUTER.into(),
            Mf::Cross => regular!(2, VEC3 of FLOAT).into(),
            Mf::Distance => {
                regular!(2, SCALAR|VECN of FLOAT_ABSTRACT_UNIMPLEMENTED -> Scalar).into()
            }
            Mf::Length => regular!(1, SCALAR|VECN of FLOAT -> Scalar).into(),
            Mf::Normalize => regular!(1, VECN of FLOAT).into(),
            Mf::FaceForward => regular!(3, VECN of FLOAT_ABSTRACT_UNIMPLEMENTED).into(),
            Mf::Reflect => regular!(2, VECN of FLOAT_ABSTRACT_UNIMPLEMENTED).into(),
            Mf::Refract => REFRACT.into(),
            Mf::Mix => MIX.into(),
            Mf::Inverse => regular!(1, MAT2X2|MAT3X3|MAT4X4 of FLOAT).into(),
            Mf::Transpose => TRANSPOSE.into(),
            Mf::Determinant => regular!(1, MAT2X2|MAT3X3|MAT4X4 of FLOAT -> Scalar).into(),
            Mf::QuantizeToF16 => regular!(1, SCALAR|VECN of F32).into(),
            Mf::ExtractBits => EXTRACT_BITS.into(),
            Mf::InsertBits => INSERT_BITS.into(),
        };

        set
    }
}

const LDEXP: List = List::from_rules(
    &const {
        const fn exponent_from_mantissa(mantissa: ir::Scalar) -> ir::Scalar {
            match mantissa.kind {
                ir::ScalarKind::AbstractFloat => ir::Scalar::ABSTRACT_INT,
                ir::ScalarKind::Float => ir::Scalar::I32,
                _ => unreachable!(),
            }
        }

        const N: usize = FLOAT_SCALARS_UNIMPLEMENTED_ABSTRACT.len() * SCALAR_OR_VECN.len();
        let mut b = RuleBuilder::<N>::new();
        let mut s = 0;
        while s < FLOAT_SCALARS_UNIMPLEMENTED_ABSTRACT.len() {
            let mantissa_scalar = FLOAT_SCALARS_UNIMPLEMENTED_ABSTRACT[s];
            let exponent_scalar = exponent_from_mantissa(mantissa_scalar);
            let mut sz = 0;
            while sz < SCALAR_OR_VECN.len() {
                let size = SCALAR_OR_VECN[sz];
                let mantissa = RuleType::new(size, mantissa_scalar);
                let exponent = RuleType::new(size, exponent_scalar);
                b.push(StaticRule::new([mantissa, exponent], mantissa));
                sz += 1;
            }
            s += 1;
        }
        b.finish()
    },
);

const OUTER: List = List::from_rules(
    &const {
        const N: usize =
            VECTOR_SIZES.len() * VECTOR_SIZES.len() * FLOAT_SCALARS_UNIMPLEMENTED_ABSTRACT.len();
        let mut b = RuleBuilder::<N>::new();
        let mut c = 0;
        while c < VECTOR_SIZES.len() {
            let cols = VECTOR_SIZES[c];
            let mut r = 0;
            while r < VECTOR_SIZES.len() {
                let rows = VECTOR_SIZES[r];
                let mut s = 0;
                while s < FLOAT_SCALARS_UNIMPLEMENTED_ABSTRACT.len() {
                    let scalar = FLOAT_SCALARS_UNIMPLEMENTED_ABSTRACT[s];
                    b.push(StaticRule::new(
                        [
                            RuleType::vector(cols, scalar),
                            RuleType::vector(rows, scalar),
                        ],
                        RuleType::matrix(cols, rows, scalar),
                    ));
                    s += 1;
                }
                r += 1;
            }
            c += 1;
        }
        b.finish()
    },
);

const REFRACT: List = List::from_rules(
    &const {
        const N: usize = VECTOR_SIZES.len() * FLOAT_SCALARS_UNIMPLEMENTED_ABSTRACT.len();
        let mut b = RuleBuilder::<N>::new();
        let mut sz = 0;
        while sz < VECTOR_SIZES.len() {
            let size = VECTOR_SIZES[sz];
            let mut s = 0;
            while s < FLOAT_SCALARS_UNIMPLEMENTED_ABSTRACT.len() {
                let scalar = FLOAT_SCALARS_UNIMPLEMENTED_ABSTRACT[s];
                let incident = RuleType::vector(size, scalar);
                let ratio = RuleType::scalar(scalar);
                b.push(StaticRule::new([incident, incident, ratio], incident));
                s += 1;
            }
            sz += 1;
        }
        b.finish()
    },
);

const TRANSPOSE: List = List::from_rules(
    &const {
        const N: usize = VECTOR_SIZES.len() * VECTOR_SIZES.len() * FLOAT_SCALARS.len();
        let mut b = RuleBuilder::<N>::new();
        let mut a_idx = 0;
        while a_idx < VECTOR_SIZES.len() {
            let a = VECTOR_SIZES[a_idx];
            let mut b_idx = 0;
            while b_idx < VECTOR_SIZES.len() {
                let rows = VECTOR_SIZES[b_idx];
                let mut s = 0;
                while s < FLOAT_SCALARS.len() {
                    let scalar = FLOAT_SCALARS[s];
                    b.push(StaticRule::new(
                        [RuleType::matrix(a, rows, scalar)],
                        RuleType::matrix(rows, a, scalar),
                    ));
                    s += 1;
                }
                b_idx += 1;
            }
            a_idx += 1;
        }
        b.finish()
    },
);

const EXTRACT_BITS: List = List::from_rules(
    &const {
        const N: usize = CONCRETE_INT_SCALARS.len() * SCALAR_OR_VECN.len();
        let mut b = RuleBuilder::<N>::new();
        let u32_ty = RuleType::scalar(ir::Scalar::U32);
        let mut s = 0;
        while s < CONCRETE_INT_SCALARS.len() {
            let scalar = CONCRETE_INT_SCALARS[s];
            let mut sz = 0;
            while sz < SCALAR_OR_VECN.len() {
                let input = RuleType::new(SCALAR_OR_VECN[sz], scalar);
                b.push(StaticRule::new([input, u32_ty, u32_ty], input));
                sz += 1;
            }
            s += 1;
        }
        b.finish()
    },
);

const INSERT_BITS: List = List::from_rules(
    &const {
        const N: usize = CONCRETE_INT_SCALARS.len() * SCALAR_OR_VECN.len();
        let mut b = RuleBuilder::<N>::new();
        let u32_ty = RuleType::scalar(ir::Scalar::U32);
        let mut s = 0;
        while s < CONCRETE_INT_SCALARS.len() {
            let scalar = CONCRETE_INT_SCALARS[s];
            let mut sz = 0;
            while sz < SCALAR_OR_VECN.len() {
                let input = RuleType::new(SCALAR_OR_VECN[sz], scalar);
                b.push(StaticRule::new([input, input, u32_ty, u32_ty], input));
                sz += 1;
            }
            s += 1;
        }
        b.finish()
    },
);

const MIX: List = List::from_rules(
    &const {
        const N: usize = FLOAT_SCALARS.len() * SCALAR_OR_VECN.len() * 2;
        let mut b = RuleBuilder::<N>::new();
        let mut s = 0;
        while s < FLOAT_SCALARS.len() {
            let scalar = FLOAT_SCALARS[s];
            let scalar_ratio = RuleType::scalar(scalar);
            let mut sz = 0;
            while sz < SCALAR_OR_VECN.len() {
                let input = RuleType::new(SCALAR_OR_VECN[sz], scalar);
                b.push(StaticRule::new([input, input, input], input));
                b.push(StaticRule::new([input, input, scalar_ratio], input));
                sz += 1;
            }
            s += 1;
        }
        b.finish()
    },
);

#[cfg(test)]
mod test {
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::ir::{MathFunction as Mf, Scalar as Sc, TypeInner as Ti, VectorSize as Vs};
    use crate::proc::overloads::OverloadSet;
    use crate::proc::{Conclusion, TypeResolution};

    fn ret_inner(rule: &crate::proc::Rule) -> &Ti {
        match rule.conclusion {
            Conclusion::Value(ref ti) => ti,
            Conclusion::Predeclared(_) => unreachable!(),
        }
    }

    fn actual_rules(fun: Mf, gctx: &crate::proc::GlobalCtx<'_>) -> Vec<(Vec<Ti>, Ti)> {
        fun.overloads()
            .overload_list(gctx)
            .into_iter()
            .map(|rule| {
                let args = rule
                    .arguments
                    .into_iter()
                    .map(|res| match res {
                        TypeResolution::Value(ti) => ti,
                        TypeResolution::Handle(_) => unreachable!(),
                    })
                    .collect();
                let ret = match rule.conclusion {
                    Conclusion::Value(ti) => ti,
                    Conclusion::Predeclared(_) => unreachable!(),
                };
                (args, ret)
            })
            .collect()
    }

    #[test]
    fn static_list_overloads_order_and_resolution() {
        let module = crate::Module::default();
        let gctx = module.to_ctx();

        let floats = [Sc::ABSTRACT_FLOAT, Sc::F32, Sc::F16, Sc::F64];
        let floats_no_abs = [Sc::F32, Sc::F16, Sc::F64];
        let ints = [Sc::I32, Sc::U32, Sc::I16, Sc::U16, Sc::I64, Sc::U64];
        let sizes = [Vs::Bi, Vs::Tri, Vs::Quad];
        let vec = |size, scalar| Ti::Vector { size, scalar };
        let mat = |columns, rows, scalar| Ti::Matrix {
            columns,
            rows,
            scalar,
        };
        let scalar_or_vec = |s| {
            [
                Ti::Scalar(s),
                vec(Vs::Bi, s),
                vec(Vs::Tri, s),
                vec(Vs::Quad, s),
            ]
        };

        let expected_ldexp: Vec<_> = floats_no_abs
            .into_iter()
            .flat_map(|s| {
                scalar_or_vec(s)
                    .into_iter()
                    .zip(scalar_or_vec(Sc::I32))
                    .map(|(m, e)| (vec![m.clone(), e], m))
            })
            .collect();
        let expected_outer: Vec<_> = sizes
            .into_iter()
            .flat_map(|c| {
                sizes.into_iter().flat_map(move |r| {
                    floats_no_abs
                        .into_iter()
                        .map(move |s| (vec![vec(c, s), vec(r, s)], mat(c, r, s)))
                })
            })
            .collect();
        let expected_refract: Vec<_> = sizes
            .into_iter()
            .flat_map(|sz| {
                floats_no_abs.into_iter().map(move |s| {
                    let v = vec(sz, s);
                    (vec![v.clone(), v.clone(), Ti::Scalar(s)], v)
                })
            })
            .collect();
        let expected_transpose: Vec<_> = sizes
            .into_iter()
            .flat_map(|a| {
                sizes.into_iter().flat_map(move |b| {
                    floats
                        .into_iter()
                        .map(move |s| (vec![mat(a, b, s)], mat(b, a, s)))
                })
            })
            .collect();
        let u32_ty = Ti::Scalar(Sc::U32);
        let expected_extract_bits: Vec<_> = ints
            .into_iter()
            .flat_map(|s| {
                scalar_or_vec(s)
                    .into_iter()
                    .map(|v| (vec![v.clone(), u32_ty.clone(), u32_ty.clone()], v))
            })
            .collect();
        let expected_insert_bits: Vec<_> = ints
            .into_iter()
            .flat_map(|s| {
                scalar_or_vec(s).into_iter().map(|v| {
                    (
                        vec![v.clone(), v.clone(), u32_ty.clone(), u32_ty.clone()],
                        v,
                    )
                })
            })
            .collect();
        let expected_mix: Vec<_> = floats
            .into_iter()
            .flat_map(|s| {
                let sr = Ti::Scalar(s);
                scalar_or_vec(s).into_iter().flat_map(move |v| {
                    [
                        (vec![v.clone(), v.clone(), v.clone()], v.clone()),
                        (vec![v.clone(), v.clone(), sr.clone()], v),
                    ]
                })
            })
            .collect();

        for (fun, arity, expected) in [
            (Mf::Ldexp, 2, expected_ldexp),
            (Mf::Outer, 2, expected_outer),
            (Mf::Refract, 3, expected_refract),
            (Mf::Transpose, 1, expected_transpose),
            (Mf::ExtractBits, 3, expected_extract_bits),
            (Mf::InsertBits, 4, expected_insert_bits),
            (Mf::Mix, 3, expected_mix),
        ] {
            let set = fun.overloads();
            assert_eq!((set.min_arguments(), set.max_arguments()), (arity, arity));
            assert_eq!(actual_rules(fun, &gctx), expected);
        }

        let concrete_mix = Mf::Mix.overloads().concrete_only(&module.types);
        assert_eq!(concrete_mix.overload_list(&gctx).len(), 24);
        assert_eq!(
            ret_inner(&concrete_mix.most_preferred()),
            &Ti::Scalar(Sc::F32)
        );

        let v3f = vec(Vs::Tri, Sc::F32);
        let pref = Mf::Mix
            .overloads()
            .arg(0, &v3f, &module.types)
            .arg(1, &v3f, &module.types)
            .arg(2, &Ti::Scalar(Sc::ABSTRACT_FLOAT), &module.types)
            .most_preferred();
        assert_eq!(
            pref.arguments,
            [
                TypeResolution::Value(v3f.clone()),
                TypeResolution::Value(v3f.clone()),
                TypeResolution::Value(Ti::Scalar(Sc::F32)),
            ],
        );
        assert_eq!(ret_inner(&pref), &v3f);
    }
}
