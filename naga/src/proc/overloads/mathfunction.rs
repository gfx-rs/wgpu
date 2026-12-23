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
    use super::*;
    use crate::ir::{MathFunction as Mf, Scalar as Sc, TypeInner as Ti, VectorSize as Vs};
    use crate::proc::{Conclusion, TypeResolution};

    fn ret_inner(rule: &crate::proc::Rule) -> &Ti {
        match rule.conclusion {
            Conclusion::Value(ref ti) => ti,
            Conclusion::Predeclared(_) => unreachable!(),
        }
    }

    #[test]
    fn static_list_overloads_order_and_resolution() {
        let module = crate::Module::default();
        let gctx = module.to_ctx();

        let vec = |size, scalar| Ti::Vector { size, scalar };
        let mat = |columns, rows, scalar| Ti::Matrix {
            columns,
            rows,
            scalar,
        };
        let cases = [
            (
                Mf::Ldexp,
                12,
                2,
                Ti::Scalar(Sc::F32),
                vec(Vs::Quad, Sc::F64),
            ),
            (
                Mf::Outer,
                27,
                2,
                mat(Vs::Bi, Vs::Bi, Sc::F32),
                mat(Vs::Quad, Vs::Quad, Sc::F64),
            ),
            (
                Mf::Refract,
                9,
                3,
                vec(Vs::Bi, Sc::F32),
                vec(Vs::Quad, Sc::F64),
            ),
            (
                Mf::Transpose,
                36,
                1,
                mat(Vs::Bi, Vs::Bi, Sc::ABSTRACT_FLOAT),
                mat(Vs::Quad, Vs::Quad, Sc::F64),
            ),
            (
                Mf::ExtractBits,
                24,
                3,
                Ti::Scalar(Sc::I32),
                vec(Vs::Quad, Sc::U64),
            ),
            (
                Mf::InsertBits,
                24,
                4,
                Ti::Scalar(Sc::I32),
                vec(Vs::Quad, Sc::U64),
            ),
            (
                Mf::Mix,
                32,
                3,
                Ti::Scalar(Sc::ABSTRACT_FLOAT),
                vec(Vs::Quad, Sc::F64),
            ),
        ];

        for (fun, len, arity, first, last) in cases {
            let set = fun.overloads();
            assert_eq!((set.min_arguments(), set.max_arguments()), (arity, arity));
            let rules = set.overload_list(&gctx);
            assert_eq!(rules.len(), len);
            assert_eq!(ret_inner(&rules[0]), &first);
            assert_eq!(ret_inner(rules.last().unwrap()), &last);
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
