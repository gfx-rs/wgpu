//! Tests of the module validator.
//!
//! There are also some validation tests in [`wgsl_errors`](super::wgsl_errors).

use naga::{
    ir::{self, Expression, Function, Module, Scalar},
    valid::{self, Capabilities, ModuleInfo, ValidationFlags},
};

#[derive(Default)]
struct TestSpanGenerator(u32);

impl TestSpanGenerator {
    fn next(&mut self) -> naga::Span {
        let span = naga::Span::new(self.0, self.0 + 1);
        self.0 += 1;
        span
    }
}

#[track_caller]
fn expect_validation_error_impl<I: IntoIterator<Item = naga::Span>>(
    module: &Module,
    validation_flags: valid::ValidationFlags,
    capabilities: valid::Capabilities,
    spans: Option<I>,
) -> naga::valid::ValidationError {
    let err = valid::Validator::new(validation_flags, capabilities)
        .validate(module)
        .expect_err("module should be invalid");

    if let Some(expected_spans_iter) = spans {
        let actual_spans = err.spans().map(|sctx| sctx.0).collect::<Vec<_>>();
        let expected_spans = expected_spans_iter.into_iter().collect::<Vec<_>>();
        assert_eq!(
            actual_spans, expected_spans,
            "expected error spans to be {expected_spans:?}, got {actual_spans:?}",
        );
    }

    err.into_inner()
}

/// Validate `module` with the given `validation_flags` and `capabilities`.
///
/// Panics if validation succeeds or fails with an error not associated with
/// `span`. Otherwise, returns the validation error.
///
/// Note that only the span is checked, not the associated context string.
#[track_caller]
fn expect_validation_error_with_span(
    module: &Module,
    validation_flags: valid::ValidationFlags,
    capabilities: valid::Capabilities,
    span: naga::Span,
) -> naga::valid::ValidationError {
    expect_validation_error_impl(
        module,
        validation_flags,
        capabilities,
        Some(core::iter::once(span)),
    )
}

/// Validation should fail if `AtomicResult` expressions are not
/// populated by `Atomic` statements.
#[test]
fn populate_atomic_result() {
    use naga::{Module, Type, TypeInner};

    /// Different variants of the test case that we want to exercise.
    enum Variant {
        /// An `AtomicResult` expression with an `Atomic` statement
        /// that populates it: valid.
        Atomic,

        /// An `AtomicResult` expression visited by an `Emit`
        /// statement: invalid.
        Emit,

        /// An `AtomicResult` expression visited by no statement at
        /// all: invalid
        None,
    }

    // Looking at uses of `variant` should make it easy to identify
    // the differences between the test cases.
    fn try_variant(
        variant: Variant,
    ) -> Result<ModuleInfo, Box<naga::WithSpan<naga::valid::ValidationError>>> {
        let span = naga::Span::default();
        let mut module = Module::default();
        let ty_u32 = module.types.insert(
            Type {
                name: Some("u32".into()),
                inner: TypeInner::Scalar(Scalar::U32),
            },
            span,
        );
        let ty_atomic_u32 = module.types.insert(
            Type {
                name: Some("atomic<u32>".into()),
                inner: TypeInner::Atomic(Scalar::U32),
            },
            span,
        );
        let var_atomic = module.global_variables.append(
            naga::GlobalVariable {
                name: Some("atomic_global".into()),
                space: naga::AddressSpace::WorkGroup,
                binding: None,
                ty: ty_atomic_u32,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            span,
        );

        let mut fun = Function::default();
        let ex_global = fun
            .expressions
            .append(Expression::GlobalVariable(var_atomic), span);
        let ex_42 = fun
            .expressions
            .append(Expression::Literal(naga::Literal::U32(42)), span);
        let ex_result = fun.expressions.append(
            Expression::AtomicResult {
                ty: ty_u32,
                comparison: false,
            },
            span,
        );

        match variant {
            Variant::Atomic => {
                fun.body.push(
                    naga::Statement::Atomic {
                        pointer: ex_global,
                        fun: naga::AtomicFunction::Add,
                        value: ex_42,
                        result: Some(ex_result),
                    },
                    span,
                );
            }
            Variant::Emit => {
                fun.body.push(
                    naga::Statement::Emit(naga::Range::new_from_bounds(ex_result, ex_result)),
                    span,
                );
            }
            Variant::None => {}
        }

        module.functions.append(fun, span);

        valid::Validator::new(
            valid::ValidationFlags::default(),
            valid::Capabilities::all(),
        )
        .validate(&module)
    }

    try_variant(Variant::Atomic).expect("module should validate");
    assert!(try_variant(Variant::Emit).is_err());
    assert!(try_variant(Variant::None).is_err());
}

#[test]
fn populate_call_result() {
    use naga::{Module, Type, TypeInner};

    /// Different variants of the test case that we want to exercise.
    enum Variant {
        /// A `CallResult` expression with an `Call` statement that
        /// populates it: valid.
        Call,

        /// A `CallResult` expression visited by an `Emit` statement:
        /// invalid.
        Emit,

        /// A `CallResult` expression visited by no statement at all:
        /// invalid
        None,
    }

    // Looking at uses of `variant` should make it easy to identify
    // the differences between the test cases.
    fn try_variant(
        variant: Variant,
    ) -> Result<ModuleInfo, Box<naga::WithSpan<naga::valid::ValidationError>>> {
        let span = naga::Span::default();
        let mut module = Module::default();
        let ty_u32 = module.types.insert(
            Type {
                name: Some("u32".into()),
                inner: TypeInner::Scalar(Scalar::U32),
            },
            span,
        );

        let mut fun_callee = Function {
            result: Some(naga::FunctionResult {
                ty: ty_u32,
                binding: None,
            }),
            ..Function::default()
        };
        let ex_42 = fun_callee
            .expressions
            .append(Expression::Literal(naga::Literal::U32(42)), span);
        fun_callee
            .body
            .push(naga::Statement::Return { value: Some(ex_42) }, span);
        let fun_callee = module.functions.append(fun_callee, span);

        let mut fun_caller = Function::default();
        let ex_result = fun_caller
            .expressions
            .append(Expression::CallResult(fun_callee), span);

        match variant {
            Variant::Call => {
                fun_caller.body.push(
                    naga::Statement::Call {
                        function: fun_callee,
                        arguments: vec![],
                        result: Some(ex_result),
                    },
                    span,
                );
            }
            Variant::Emit => {
                fun_caller.body.push(
                    naga::Statement::Emit(naga::Range::new_from_bounds(ex_result, ex_result)),
                    span,
                );
            }
            Variant::None => {}
        }

        module.functions.append(fun_caller, span);

        valid::Validator::new(
            valid::ValidationFlags::default(),
            valid::Capabilities::all(),
        )
        .validate(&module)
    }

    try_variant(Variant::Call).expect("should validate");
    assert!(try_variant(Variant::Emit).is_err());
    assert!(try_variant(Variant::None).is_err());
}

#[test]
fn emit_workgroup_uniform_load_result() {
    use naga::{Module, Type, TypeInner};

    // We want to ensure that the *only* problem with the code is the
    // use of an `Emit` statement instead of an `Atomic` statement. So
    // validate two versions of the module varying only in that
    // aspect.
    //
    // Looking at uses of the `wg_load` makes it easy to identify the
    // differences between the two variants.
    fn variant(
        wg_load: bool,
    ) -> Result<ModuleInfo, Box<naga::WithSpan<naga::valid::ValidationError>>> {
        let span = naga::Span::default();
        let mut module = Module::default();
        let ty_u32 = module.types.insert(
            Type {
                name: Some("u32".into()),
                inner: TypeInner::Scalar(Scalar::U32),
            },
            span,
        );
        let var_workgroup = module.global_variables.append(
            naga::GlobalVariable {
                name: Some("workgroup_global".into()),
                space: naga::AddressSpace::WorkGroup,
                binding: None,
                ty: ty_u32,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            span,
        );

        let mut fun = Function::default();
        let ex_global = fun
            .expressions
            .append(Expression::GlobalVariable(var_workgroup), span);
        let ex_result = fun
            .expressions
            .append(Expression::WorkGroupUniformLoadResult { ty: ty_u32 }, span);

        if wg_load {
            fun.body.push(
                naga::Statement::WorkGroupUniformLoad {
                    pointer: ex_global,
                    result: ex_result,
                },
                span,
            );
        } else {
            fun.body.push(
                naga::Statement::Emit(naga::Range::new_from_bounds(ex_result, ex_result)),
                span,
            );
        }

        module.functions.append(fun, span);

        valid::Validator::new(
            valid::ValidationFlags::default(),
            valid::Capabilities::all(),
        )
        .validate(&module)
    }

    variant(true).expect("module should validate");
    assert!(variant(false).is_err());
}

#[test]
fn builtin_cross_product_args() {
    use naga::{MathFunction, Module, Type, TypeInner, VectorSize};

    // We want to ensure that the *only* problem with the code is the
    // arity of the call, or the size of the vectors passed to
    // `cross`. So validate different versions of the module varying
    // only in those aspects.
    //
    // Looking at uses of `size` and `arity` makes it easy to identify
    // the differences between the variants.
    fn variant(
        size: VectorSize,
        arity: usize,
    ) -> Result<ModuleInfo, Box<naga::WithSpan<naga::valid::ValidationError>>> {
        let span = naga::Span::default();
        let mut module = Module::default();
        let ty_vec3f = module.types.insert(
            Type {
                name: Some("vecnf".into()),
                inner: TypeInner::Vector {
                    size: VectorSize::Tri,
                    scalar: Scalar::F32,
                },
            },
            span,
        );
        let ty_vecnf = module.types.insert(
            Type {
                name: Some("vecnf".into()),
                inner: TypeInner::Vector {
                    size,
                    scalar: Scalar::F32,
                },
            },
            span,
        );

        let mut fun = Function {
            result: Some(naga::ir::FunctionResult {
                ty: ty_vec3f,
                binding: None,
            }),
            ..Function::default()
        };
        let ex_zero = fun
            .expressions
            .append(Expression::ZeroValue(ty_vecnf), span);
        let ex_cross = fun.expressions.append(
            Expression::Math {
                fun: MathFunction::Cross,
                arg: ex_zero,
                arg1: (arity >= 2).then_some(ex_zero),
                arg2: (arity >= 3).then_some(ex_zero),
                arg3: (arity >= 4).then_some(ex_zero),
            },
            span,
        );

        fun.body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(ex_cross, ex_cross)),
            span,
        );
        fun.body.push(
            naga::Statement::Return {
                value: Some(ex_cross),
            },
            span,
        );

        module.functions.append(fun, span);

        valid::Validator::new(
            valid::ValidationFlags::default(),
            valid::Capabilities::all(),
        )
        .validate(&module)
    }

    assert!(variant(VectorSize::Bi, 2).is_err());

    assert!(variant(VectorSize::Tri, 1).is_err());
    variant(VectorSize::Tri, 2).expect("module should validate");
    assert!(variant(VectorSize::Tri, 3).is_err());
    assert!(variant(VectorSize::Tri, 4).is_err());

    assert!(variant(VectorSize::Quad, 2).is_err());
}

#[test]
fn builtin_sign_unsigned_arg() {
    use naga::{MathFunction, Type, TypeInner, VectorSize};

    fn variant(scalar: Scalar) -> Result<ModuleInfo, Box<valid::ValidationError>> {
        let span = naga::Span::default();
        let mut module = Module::default();
        let ty_vec4 = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Vector {
                    size: VectorSize::Quad,
                    scalar,
                },
            },
            span,
        );

        let mut fun = Function {
            result: Some(naga::ir::FunctionResult {
                ty: ty_vec4,
                binding: None,
            }),
            ..Function::default()
        };
        let ex_zero = fun.expressions.append(Expression::ZeroValue(ty_vec4), span);
        let ex_sign = fun.expressions.append(
            Expression::Math {
                fun: MathFunction::Sign,
                arg: ex_zero,
                arg1: None,
                arg2: None,
                arg3: None,
            },
            span,
        );

        fun.body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(ex_sign, ex_sign)),
            span,
        );
        fun.body.push(
            naga::Statement::Return {
                value: Some(ex_sign),
            },
            span,
        );

        module.functions.append(fun, span);

        valid::Validator::new(ValidationFlags::default(), Capabilities::all())
            .validate(&module)
            .map_err(|err| Box::new(err.into_inner()))
    }

    variant(Scalar::I32).expect("module should validate");
    assert!(matches!(
        variant(Scalar::U32).map_err(|e| *e),
        Err(valid::ValidationError::Function {
            source: valid::FunctionError::Expression {
                source: valid::ExpressionError::Type(
                    naga::proc::ResolveError::BuiltinArgumentsInvalid(_)
                ),
                ..
            },
            ..
        })
    ));
}

/// `GLSL.std.450` trigonometric, exponential and logarithmic instructions
/// accept only 16- and 32-bit floats, so `f64` arguments must be rejected.
#[test]
fn builtin_transcendental_f64_arg() {
    use naga::{MathFunction, Type, TypeInner};

    fn variant(
        fun_kind: MathFunction,
        scalar: Scalar,
    ) -> Result<ModuleInfo, Box<valid::ValidationError>> {
        let span = naga::Span::default();
        let mut module = Module::default();
        let ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Scalar(scalar),
            },
            span,
        );

        let mut fun = Function {
            result: Some(naga::ir::FunctionResult { ty, binding: None }),
            ..Function::default()
        };
        let ex_zero = fun.expressions.append(Expression::ZeroValue(ty), span);
        let arg1 = (fun_kind.argument_count() == 2).then_some(ex_zero);
        let ex_math = fun.expressions.append(
            Expression::Math {
                fun: fun_kind,
                arg: ex_zero,
                arg1,
                arg2: None,
                arg3: None,
            },
            span,
        );

        fun.body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(ex_math, ex_math)),
            span,
        );
        fun.body.push(
            naga::Statement::Return {
                value: Some(ex_math),
            },
            span,
        );

        module.functions.append(fun, span);

        valid::Validator::new(ValidationFlags::default(), Capabilities::all())
            .validate(&module)
            .map_err(|err| Box::new(err.into_inner()))
    }

    variant(MathFunction::Sqrt, Scalar::F64).expect("f64 sqrt should validate");
    for fun_kind in [
        MathFunction::Sin,
        MathFunction::Cos,
        MathFunction::Tan,
        MathFunction::Asin,
        MathFunction::Acos,
        MathFunction::Atan,
        MathFunction::Sinh,
        MathFunction::Cosh,
        MathFunction::Tanh,
        MathFunction::Asinh,
        MathFunction::Acosh,
        MathFunction::Atanh,
        MathFunction::Atan2,
        MathFunction::Radians,
        MathFunction::Degrees,
        MathFunction::Exp,
        MathFunction::Exp2,
        MathFunction::Log,
        MathFunction::Log2,
        MathFunction::Pow,
    ] {
        variant(fun_kind, Scalar::F32)
            .unwrap_or_else(|e| panic!("f32 {fun_kind:?} should validate: {e:?}"));
        assert!(
            matches!(
                variant(fun_kind, Scalar::F64).map_err(|e| *e),
                Err(valid::ValidationError::Function {
                    source: valid::FunctionError::Expression {
                        source: valid::ExpressionError::Type(
                            naga::proc::ResolveError::BuiltinArgumentsInvalid(_)
                        ),
                        ..
                    },
                    ..
                })
            ),
            "f64 {fun_kind:?} should be rejected"
        );
    }
}

#[test]
fn bitcast_operand_and_result_types() {
    use naga::{Type, TypeInner, VectorSize};

    fn variant(src: TypeInner, dst: TypeInner) -> Result<ModuleInfo, Box<valid::ValidationError>> {
        let span = naga::Span::default();
        let mut module = Module::default();
        let ty_src = module.types.insert(
            Type {
                name: None,
                inner: src,
            },
            span,
        );
        let ty_dst = module.types.insert(
            Type {
                name: None,
                inner: dst,
            },
            span,
        );

        let mut fun = Function {
            result: Some(naga::ir::FunctionResult {
                ty: ty_dst,
                binding: None,
            }),
            ..Function::default()
        };
        let ex_zero = fun.expressions.append(Expression::ZeroValue(ty_src), span);
        let ex_bitcast = fun.expressions.append(
            Expression::Bitcast {
                expr: ex_zero,
                ty: ty_dst,
            },
            span,
        );
        fun.body.push(
            naga::Statement::Emit(naga::Range::new_from_bounds(ex_bitcast, ex_bitcast)),
            span,
        );
        fun.body.push(
            naga::Statement::Return {
                value: Some(ex_bitcast),
            },
            span,
        );
        module.functions.append(fun, span);

        valid::Validator::new(ValidationFlags::default(), Capabilities::all())
            .validate(&module)
            .map_err(|err| Box::new(err.into_inner()))
    }

    let vector = |size, scalar| TypeInner::Vector { size, scalar };
    let scalar = TypeInner::Scalar;

    for (src, dst) in [
        (scalar(Scalar::U32), scalar(Scalar::F32)),
        (scalar(Scalar::F32), scalar(Scalar::I32)),
        (scalar(Scalar::U64), scalar(Scalar::I64)),
        (
            vector(VectorSize::Tri, Scalar::U32),
            vector(VectorSize::Tri, Scalar::F32),
        ),
        (vector(VectorSize::Bi, Scalar::F16), scalar(Scalar::U32)),
        (scalar(Scalar::I32), vector(VectorSize::Bi, Scalar::F16)),
        (
            vector(VectorSize::Quad, Scalar::F16),
            vector(VectorSize::Bi, Scalar::F32),
        ),
        (
            vector(VectorSize::Bi, Scalar::U32),
            vector(VectorSize::Quad, Scalar::F16),
        ),
        (scalar(Scalar::F16), scalar(Scalar::I16)),
        (scalar(Scalar::U16), scalar(Scalar::F16)),
        (
            vector(VectorSize::Bi, Scalar::F16),
            vector(VectorSize::Bi, Scalar::U16),
        ),
        (
            vector(VectorSize::Tri, Scalar::I16),
            vector(VectorSize::Tri, Scalar::F16),
        ),
        (scalar(Scalar::U32), scalar(Scalar::U32)),
    ] {
        variant(src.clone(), dst.clone())
            .unwrap_or_else(|err| panic!("bitcast from {src:?} to {dst:?} should be valid: {err}"));
    }

    for (src, dst) in [
        (scalar(Scalar::U32), scalar(Scalar::BOOL)),
        (scalar(Scalar::BOOL), scalar(Scalar::U32)),
        (scalar(Scalar::U32), scalar(Scalar::U64)),
        (
            vector(VectorSize::Bi, Scalar::U32),
            vector(VectorSize::Tri, Scalar::U32),
        ),
        (vector(VectorSize::Tri, Scalar::F16), scalar(Scalar::U32)),
        (vector(VectorSize::Bi, Scalar::F16), scalar(Scalar::U64)),
        (scalar(Scalar::F16), scalar(Scalar::I32)),
        (
            vector(VectorSize::Bi, Scalar::I16),
            vector(VectorSize::Quad, Scalar::F16),
        ),
        (
            TypeInner::Matrix {
                columns: VectorSize::Bi,
                rows: VectorSize::Bi,
                scalar: Scalar::F32,
            },
            vector(VectorSize::Quad, Scalar::F32),
        ),
    ] {
        let err = variant(src.clone(), dst.clone()).expect_err(&format!(
            "bitcast from {src:?} to {dst:?} should be invalid"
        ));
        assert!(
            matches!(
                *err,
                valid::ValidationError::Function {
                    source: valid::FunctionError::Expression {
                        source: valid::ExpressionError::InvalidBitcast(_),
                        ..
                    },
                    ..
                }
            ),
            "unexpected error for bitcast from {src:?} to {dst:?}: {err:?}"
        );
    }
}

#[test]
fn incompatible_interpolation_and_sampling_types() {
    use dummy_interpolation_shader::DummyInterpolationShader;

    // NOTE: Things we expect to actually compile are in the `interpolate` snapshot test.
    use itertools::Itertools;

    let invalid_shader_module = |interpolation_and_sampling| {
        let (interpolation, sampling) = interpolation_and_sampling;

        let valid = matches!(
            (interpolation, sampling),
            (_, None)
                | (
                    naga::Interpolation::Perspective | naga::Interpolation::Linear,
                    Some(
                        naga::Sampling::Center | naga::Sampling::Centroid | naga::Sampling::Sample
                    ),
                )
                | (
                    naga::Interpolation::Flat,
                    Some(naga::Sampling::First | naga::Sampling::Either)
                )
                | (naga::Interpolation::PerVertex, Some(naga::Sampling::Center))
        );

        if valid {
            None
        } else {
            let DummyInterpolationShader {
                source,
                module,
                interpolate_attr,
                entry_point: _,
            } = DummyInterpolationShader::new(interpolation, sampling);
            Some((
                source,
                module,
                interpolation,
                sampling.expect("default interpolation sampling should be valid"),
                interpolate_attr,
            ))
        }
    };

    // Note: `PerVertex` is excluded here because its invalid sampling combinations produce
    // `VaryingError::InvalidPerVertexSampling` rather than `InvalidInterpolationSamplingCombination`.
    let invalid_cases = [
        naga::Interpolation::Flat,
        naga::Interpolation::Linear,
        naga::Interpolation::Perspective,
    ]
    .into_iter()
    .cartesian_product(
        [
            naga::Sampling::Either,
            naga::Sampling::First,
            naga::Sampling::Sample,
            naga::Sampling::Center,
            naga::Sampling::Centroid,
        ]
        .into_iter()
        .map(Some)
        .chain([None]),
    )
    .filter_map(invalid_shader_module);

    for (invalid_source, invalid_module, interpolation, sampling, interpolate_attr) in invalid_cases
    {
        let err = valid::Validator::new(Default::default(), valid::Capabilities::all())
            .validate(&invalid_module)
            .expect_err(&format!(
                "module should be invalid for {interpolate_attr:?}"
            ));
        assert!(dbg!(err.emit_to_string(&invalid_source)).contains(&dbg!(
            naga::valid::VaryingError::InvalidInterpolationSamplingCombination {
                interpolation,
                sampling,
            }
            .to_string()
        )),);
    }
}

#[test]
fn no_flat_first_in_glsl() {
    use dummy_interpolation_shader::DummyInterpolationShader;

    let DummyInterpolationShader {
        source: _,
        module,
        interpolate_attr,
        entry_point,
    } = DummyInterpolationShader::new(naga::Interpolation::Flat, Some(naga::Sampling::First));

    let mut validator = naga::valid::Validator::new(Default::default(), Default::default());
    let module_info = validator.validate(&module).unwrap();

    let options = Default::default();
    let pipeline_options = naga::back::glsl::PipelineOptions {
        shader_stage: naga::ShaderStage::Fragment,
        entry_point: entry_point.to_owned(),
        multiview: None,
    };
    let mut glsl_writer = naga::back::glsl::Writer::new(
        String::new(),
        &options,
        &pipeline_options,
        Default::default(),
    );

    let err = glsl_writer
        .write(&module, &module_info)
        .expect_err(&format!(
            "`{interpolate_attr}` should fail backend validation"
        ));

    assert!(matches!(
        err,
        naga::back::glsl::Error::FirstSamplingNotSupported
    ));
}

#[test]
fn no_linear_interpolation_in_glsl_es() {
    use dummy_interpolation_shader::DummyInterpolationShader;

    let DummyInterpolationShader {
        source: _,
        module,
        interpolate_attr,
        entry_point,
    } = DummyInterpolationShader::new(naga::Interpolation::Linear, None);

    let mut validator = naga::valid::Validator::new(Default::default(), valid::Capabilities::all());
    let module_info = validator.validate(&module).unwrap();

    let options = naga::back::glsl::Options {
        version: naga::back::glsl::Version::Embedded {
            version: 300,
            is_webgl: true,
        },
        ..Default::default()
    };
    let pipeline_options = naga::back::glsl::PipelineOptions {
        shader_stage: naga::ShaderStage::Fragment,
        entry_point: entry_point.to_owned(),
        multiview: None,
    };
    let err = naga::back::glsl::Writer::new(
        String::new(),
        &options,
        &pipeline_options,
        Default::default(),
    )
    .write(&module, &module_info)
    .err()
    .unwrap_or_else(|| {
        panic!("`{interpolate_attr}` should fail backend validation on GLSL ES");
    });

    // The message must name the version and the feature, so that it is actionable.
    assert_eq!(
        err.to_string(),
        "GLSL 300 es doesn't support the required feature(s): NOPERSPECTIVE_QUALIFIER"
    );
}

mod dummy_interpolation_shader {
    pub struct DummyInterpolationShader {
        pub source: String,
        pub module: naga::Module,
        pub interpolate_attr: String,
        pub entry_point: &'static str,
    }

    impl DummyInterpolationShader {
        pub fn new(interpolation: naga::Interpolation, sampling: Option<naga::Sampling>) -> Self {
            // NOTE: If you have to add variants below, make sure to add them to the
            // `cartesian_product`'d combinations in tests around here!
            let interpolation_str = match interpolation {
                naga::Interpolation::Flat => "flat",
                naga::Interpolation::Linear => "linear",
                naga::Interpolation::Perspective => "perspective",
                naga::Interpolation::PerVertex => "per_vertex",
            };
            let sampling_str = match sampling {
                None => String::new(),
                Some(sampling) => format!(
                    ", {}",
                    match sampling {
                        naga::Sampling::First => "first",
                        naga::Sampling::Either => "either",
                        naga::Sampling::Center => "center",
                        naga::Sampling::Centroid => "centroid",
                        naga::Sampling::Sample => "sample",
                    }
                ),
            };
            let member_type = match interpolation {
                naga::Interpolation::Perspective | naga::Interpolation::Linear => "f32",
                naga::Interpolation::Flat => "u32",
                naga::Interpolation::PerVertex => "array<u32, 3>",
            };

            let enable_extension = if interpolation == naga::Interpolation::PerVertex {
                "enable wgpu_per_vertex;\n\n"
            } else {
                ""
            };
            let interpolate_attr = format!("@interpolate({interpolation_str}{sampling_str})");
            let source = format!(
                "\
                {enable_extension}
                struct VertexOutput {{
    @location(0) {interpolate_attr} member: {member_type},
}}

@fragment
fn main(input: VertexOutput) {{
    // ...
}}
"
            );
            let module = naga::front::wgsl::parse_str(&source).unwrap();

            Self {
                source,
                module,
                interpolate_attr,
                entry_point: "main",
            }
        }
    }
}

struct BindingArrayFixture {
    module: Module,
    span: naga::Span,
    ty_u32: naga::Handle<naga::Type>,
    ty_array: naga::Handle<naga::Type>,
    ty_struct: naga::Handle<naga::Type>,
    validator: naga::valid::Validator,
}

impl BindingArrayFixture {
    fn new() -> Self {
        let mut module = Module::default();
        let span = naga::Span::default();
        let ty_u32 = module.types.insert(
            naga::Type {
                name: Some("u32".into()),
                inner: naga::TypeInner::Scalar(naga::Scalar::U32),
            },
            span,
        );
        let ty_array = module.types.insert(
            naga::Type {
                name: Some("array<u32, 10>".into()),
                inner: naga::TypeInner::Array {
                    base: ty_u32,
                    size: naga::ArraySize::Constant(core::num::NonZeroU32::new(10).unwrap()),
                    stride: 4,
                },
            },
            span,
        );
        let ty_struct = module.types.insert(
            naga::Type {
                name: Some("S".into()),
                inner: naga::TypeInner::Struct {
                    members: vec![naga::StructMember {
                        name: Some("m".into()),
                        ty: ty_u32,
                        binding: None,
                        offset: 0,
                    }],
                    span: 4,
                },
            },
            span,
        );
        let validator = naga::valid::Validator::new(Default::default(), Default::default());
        BindingArrayFixture {
            module,
            span,
            ty_u32,
            ty_array,
            ty_struct,
            validator,
        }
    }
}

#[test]
fn binding_arrays_hold_structs() {
    let mut t = BindingArrayFixture::new();
    let _binding_array = t.module.types.insert(
        naga::Type {
            name: Some("binding_array_of_struct".into()),
            inner: naga::TypeInner::BindingArray {
                base: t.ty_struct,
                size: naga::ArraySize::Dynamic,
            },
        },
        t.span,
    );

    assert!(t.validator.validate(&t.module).is_ok());
}

#[test]
fn binding_arrays_cannot_hold_arrays() {
    let mut t = BindingArrayFixture::new();
    let _binding_array = t.module.types.insert(
        naga::Type {
            name: Some("binding_array_of_array".into()),
            inner: naga::TypeInner::BindingArray {
                base: t.ty_array,
                size: naga::ArraySize::Dynamic,
            },
        },
        t.span,
    );

    assert!(t.validator.validate(&t.module).is_err());
}

#[test]
fn binding_arrays_cannot_hold_scalars() {
    let mut t = BindingArrayFixture::new();
    let _binding_array = t.module.types.insert(
        naga::Type {
            name: Some("binding_array_of_scalar".into()),
            inner: naga::TypeInner::BindingArray {
                base: t.ty_u32,
                size: naga::ArraySize::Dynamic,
            },
        },
        t.span,
    );

    assert!(t.validator.validate(&t.module).is_err());
}

#[test]
fn validation_error_messages() {
    let cases = [(
        r#"@group(0) @binding(0) var my_sampler: sampler;

                fn foo(tex: texture_2d<f32>) -> vec4<f32> {
                    return textureSampleLevel(tex, my_sampler, vec2f(0, 0), 0.0);
                }

                fn main() {
                    foo();
                }
            "#,
        "\
error: Function [1] 'main' is invalid
  ┌─ wgsl:7:17
  │\x20\x20
7 │ ╭                 fn main() {
8 │ │                     foo();
  │ │                     ^^^^^ invalid function call
9 │ │                 }
  │ ╰─────────────────^ naga::ir::Function [1]
  │\x20\x20
  = Call to [0] is invalid
  = Requires 1 arguments, but 0 are provided

",
    )];

    for (source, expected_err) in cases {
        let module = naga::front::wgsl::parse_str(source).unwrap();
        let err = valid::Validator::new(Default::default(), valid::Capabilities::all())
            .validate(&module)
            .expect_err("module should be invalid");
        println!("{}", err.emit_to_string(source));
        assert_eq!(err.emit_to_string(source), expected_err);
    }
}

#[test]
fn bad_texture_dimensions_level() {
    fn validate(level: &str) -> Result<ModuleInfo, Box<naga::valid::ValidationError>> {
        let source = format!(
            r#"
            @group(0) @binding(0)
            var t: texture_1d<f32>;
            fn f() -> u32 {{
              return textureDimensions(t, {level});
            }}
       "#
        );
        let module = naga::front::wgsl::parse_str(&source).expect("module should parse");
        valid::Validator::new(Default::default(), valid::Capabilities::all())
            .validate(&module)
            .map_err(|err| Box::new(err.into_inner())) // discard spans
    }

    fn is_bad_level_error(result: Result<ModuleInfo, Box<naga::valid::ValidationError>>) -> bool {
        matches!(
            result.map_err(|e| *e),
            Err(naga::valid::ValidationError::Function {
                handle: _,
                name: _,
                source: naga::valid::FunctionError::Expression {
                    handle: _,
                    source: naga::valid::ExpressionError::InvalidImageOtherIndexType(_),
                },
            })
        )
    }

    assert!(is_bad_level_error(validate("true")));
    assert!(is_bad_level_error(validate("1.0")));
    assert!(validate("1").is_ok());
    assert!(validate("1i").is_ok());
    assert!(validate("1").is_ok());
}

// Adds IR for `override len: u32` and the type `array<u32, len>`.
fn make_override_array(module: &mut ir::Module) -> naga::Handle<ir::Type> {
    let span = naga::Span::default();

    let ty_u32 = module.types.insert(
        ir::Type {
            name: Some("u32".into()),
            inner: ir::TypeInner::Scalar(Scalar::U32),
        },
        span,
    );

    let len = module.overrides.append(
        ir::Override {
            name: Some("len".into()),
            id: None,
            ty: ty_u32,
            init: None,
        },
        span,
    );

    module.types.insert(
        ir::Type {
            name: Some("array<u32, len>".into()),
            inner: ir::TypeInner::Array {
                base: ty_u32,
                size: ir::ArraySize::Pending(len),
                stride: 4,
            },
        },
        span,
    )
}

// Adds IR for type `array<u32>`.
fn make_runtime_array(module: &mut ir::Module) -> naga::Handle<ir::Type> {
    let span = naga::Span::default();

    let ty_u32 = module.types.insert(
        ir::Type {
            name: Some("u32".into()),
            inner: ir::TypeInner::Scalar(Scalar::U32),
        },
        span,
    );

    module.types.insert(
        ir::Type {
            name: Some("array<u32>".into()),
            inner: ir::TypeInner::Array {
                base: ty_u32,
                size: ir::ArraySize::Dynamic,
                stride: 4,
            },
        },
        span,
    )
}

// Adds a local variable `var x: ty = ty();`.
fn make_zero_value_local_variable(fun: &mut Function, ty: naga::Handle<ir::Type>) {
    let span = naga::Span::default();

    let ex_zero = fun.expressions.append(Expression::ZeroValue(ty), span);

    fun.local_variables.append(
        naga::LocalVariable {
            name: Some("x".into()),
            ty,
            init: Some(ex_zero),
        },
        span,
    );
}

#[test]
fn invalid_local_var_override_sized_array() {
    // Similar to a test in wgsl_errors::invalid_local_vars.
    // ```
    // override len: u32;
    // var<workgroup> arr: array<u32, len>;
    // fn f() {
    //     var x: array<u32, len> = arr;
    // }
    // ```
    let span = naga::Span::default();
    let mut module = ir::Module::default();

    let ty_array = make_override_array(&mut module);

    let var_arr = module.global_variables.append(
        naga::GlobalVariable {
            name: Some("arr".into()),
            space: naga::AddressSpace::WorkGroup,
            binding: None,
            ty: ty_array,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        span,
    );

    let mut fun = Function {
        name: Some("f".into()),
        ..Default::default()
    };

    let ex_global = fun
        .expressions
        .append(Expression::GlobalVariable(var_arr), span);
    let ex_load = fun
        .expressions
        .append(Expression::Load { pointer: ex_global }, span);

    fun.local_variables.append(
        naga::LocalVariable {
            name: Some("x".into()),
            ty: ty_array,
            init: Some(ex_load),
        },
        span,
    );

    module.functions.append(fun, span);

    let err = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .expect_err("module should be invalid")
        .into_inner();

    assert!(matches!(
        err,
        valid::ValidationError::Function {
            source: valid::FunctionError::LocalVariable {
                name: local_var_name,
                source: valid::LocalVariableError::InvalidType(_),
                ..
            },
            ..
        } if local_var_name == "x"
    ));
}

#[test]
fn invalid_zero_value_runtime_array() {
    // Similar to a test in wgsl_errors::invalid_zero_value_constructors.
    // ```
    // fn main() {
    //     var x = array<u32>();
    // }
    // ```
    let span = naga::Span::default();
    let mut module = ir::Module::default();

    let ty_array = make_runtime_array(&mut module);

    let mut fun = Function {
        name: Some("f".into()),
        ..Default::default()
    };

    make_zero_value_local_variable(&mut fun, ty_array);

    module.functions.append(fun, span);

    let err = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .expect_err("module should be invalid")
        .into_inner();

    assert!(matches!(
        err,
        valid::ValidationError::Function {
            source: valid::FunctionError::LocalVariable {
                name: local_var_name,
                source: valid::LocalVariableError::InvalidType(_),
                ..
            },
            ..
        } if local_var_name == "x"
    ));
}

#[test]
fn invalid_zero_value_override_array() {
    // Similar to a test in wgsl_errors::invalid_zero_value_constructors.
    // ```
    // override len: u32;
    // fn main() {
    //     var x = array<u32, len>();
    // }
    // ```
    let span = naga::Span::default();
    let mut module = ir::Module::default();

    let ty_array = make_override_array(&mut module);

    let mut fun = Function {
        name: Some("f".into()),
        ..Default::default()
    };

    make_zero_value_local_variable(&mut fun, ty_array);

    module.functions.append(fun, span);

    let err = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .expect_err("module should be invalid")
        .into_inner();

    assert!(matches!(
        err,
        valid::ValidationError::Function {
            source: valid::FunctionError::LocalVariable {
                name: local_var_name,
                source: valid::LocalVariableError::InvalidType(_),
                ..
            },
            ..
        } if local_var_name == "x"
    ));
}

#[test]
fn invalid_zero_value_texture() {
    // Similar to a test in wgsl_errors::invalid_zero_value_constructors.
    // ```
    // fn main() {
    //     var x = texture_2d<f32>();
    // }
    // ```
    use naga::{ImageClass, ImageDimension, Module, Type, TypeInner};

    let span = naga::Span::default();
    let mut module = Module::default();

    let ty_texture = module.types.insert(
        Type {
            name: Some("texture_2d<f32>".into()),
            inner: TypeInner::Image {
                dim: ImageDimension::D2,
                arrayed: false,
                class: ImageClass::Sampled {
                    kind: naga::ScalarKind::Float,
                    multi: false,
                },
            },
        },
        span,
    );

    let mut fun = Function {
        name: Some("f".into()),
        ..Default::default()
    };

    make_zero_value_local_variable(&mut fun, ty_texture);

    module.functions.append(fun, span);

    let err = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .expect_err("module should be invalid")
        .into_inner();

    assert!(matches!(
        err,
        valid::ValidationError::Function {
            source: valid::FunctionError::LocalVariable {
                name: local_var_name,
                source: valid::LocalVariableError::InvalidType(_),
                ..
            },
            ..
        } if local_var_name == "x"
    ));
}

/// Test for non-zero-value runtime-sized array constructor.
#[test]
fn invalid_constructor_runtime_array() {
    // Similar to a test in wgsl_errors::invalid_zero_value_constructors.
    // ```
    // fn main() {
    //     var x = array<u32>(0, 1, 2);
    // }
    // ```
    let span = naga::Span::default();
    let mut module = ir::Module::default();

    let ty_array = make_runtime_array(&mut module);

    let mut fun = Function {
        name: Some("f".into()),
        ..Default::default()
    };

    // Create component expressions
    let ex_0 = fun
        .expressions
        .append(Expression::Literal(naga::Literal::U32(0)), span);
    let ex_1 = fun
        .expressions
        .append(Expression::Literal(naga::Literal::U32(1)), span);
    let ex_2 = fun
        .expressions
        .append(Expression::Literal(naga::Literal::U32(2)), span);

    // Create a Compose expression to construct the array
    let ex_compose = fun.expressions.append(
        Expression::Compose {
            ty: ty_array,
            components: vec![ex_0, ex_1, ex_2],
        },
        span,
    );

    fun.local_variables.append(
        naga::LocalVariable {
            name: Some("x".into()),
            ty: ty_array,
            init: Some(ex_compose),
        },
        span,
    );

    module.functions.append(fun, span);

    let err = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .expect_err("module should be invalid")
        .into_inner();

    assert!(matches!(
        err,
        valid::ValidationError::Function {
            source: valid::FunctionError::LocalVariable {
                name: local_var_name,
                source: valid::LocalVariableError::InvalidType(_),
                ..
            },
            ..
        } if local_var_name == "x"
    ));
}

#[test]
fn invalid_constructor_unsized_struct() {
    // Similar to a test in wgsl_errors::invalid_zero_value_constructors:
    // ```
    // struct Unsized { data: array<f32> }
    // fn main() {
    //     var x: Unsized = Unsized();
    // }
    // ```
    use naga::{Module, StructMember, Type, TypeInner};

    let span = naga::Span::default();
    let mut module = Module::default();

    let ty_array = make_runtime_array(&mut module);

    let ty_unsized = module.types.insert(
        Type {
            name: Some("Unsized".into()),
            inner: TypeInner::Struct {
                members: vec![StructMember {
                    name: Some("data".into()),
                    ty: ty_array,
                    binding: None,
                    offset: 0,
                }],
                span: 4,
            },
        },
        span,
    );

    let mut fun = Function {
        name: Some("main".into()),
        ..Default::default()
    };

    make_zero_value_local_variable(&mut fun, ty_unsized);

    module.functions.append(fun, span);

    let err = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .expect_err("module should be invalid")
        .into_inner();

    assert!(matches!(
        err,
        valid::ValidationError::Function {
            source: valid::FunctionError::LocalVariable {
                source: valid::LocalVariableError::InvalidType(_),
                ..
            },
            ..
        },
    ));
}

#[test]
fn arity_check() {
    use ir::MathFunction as Mf;
    use naga::Span;
    let _ = env_logger::builder().is_test(true).try_init();

    type Result = core::result::Result<ModuleInfo, Box<naga::valid::ValidationError>>;

    fn validate(fun: ir::MathFunction, args: &[usize]) -> Result {
        let nowhere = Span::default();
        let mut module = ir::Module::default();
        let ty_f32 = module.types.insert(
            ir::Type {
                name: Some("f32".to_string()),
                inner: ir::TypeInner::Scalar(ir::Scalar::F32),
            },
            nowhere,
        );
        let mut f = ir::Function {
            result: Some(ir::FunctionResult {
                ty: ty_f32,
                binding: None,
            }),
            ..ir::Function::default()
        };
        let ex_zero = f
            .expressions
            .append(ir::Expression::ZeroValue(ty_f32), nowhere);
        let ex_pow = f.expressions.append(
            dbg!(ir::Expression::Math {
                fun,
                arg: ex_zero,
                arg1: args.contains(&1).then_some(ex_zero),
                arg2: args.contains(&2).then_some(ex_zero),
                arg3: args.contains(&3).then_some(ex_zero),
            }),
            nowhere,
        );
        f.body = ir::Block::from_vec(vec![
            ir::Statement::Emit(naga::Range::new_from_bounds(ex_pow, ex_pow)),
            ir::Statement::Return {
                value: Some(ex_pow),
            },
        ]);
        module.functions.append(f, nowhere);
        valid::Validator::new(Default::default(), valid::Capabilities::all())
            .validate(&module)
            .map_err(|err| Box::new(err.into_inner())) // discard spans
    }

    assert!(validate(Mf::Sin, &[]).is_ok());
    assert!(validate(Mf::Sin, &[1]).is_err());
    assert!(validate(Mf::Sin, &[3]).is_err());
    assert!(validate(Mf::Pow, &[1]).is_ok());
    assert!(validate(Mf::Pow, &[3]).is_err());
}

#[test]
fn global_use_scalar() {
    let source = "
@group(0) @binding(0)
var<storage, read_write> global: u32;

@compute @workgroup_size(64)
fn main() {
    let used = &global;
}
    ";

    let module = naga::front::wgsl::parse_str(source).expect("module should parse");
    let info = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .unwrap();

    let global = module.global_variables.iter().next().unwrap().0;
    assert_eq!(
        info.get_entry_point(0)[global],
        naga::valid::GlobalUse::QUERY
    );
}

#[test]
fn global_use_array() {
    let source = "
@group(0) @binding(0)
var<storage, read_write> global: array<f32>;

@compute @workgroup_size(64)
fn main() {
    let used = &global;
}
    ";

    let module = naga::front::wgsl::parse_str(source).expect("module should parse");
    let info = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .unwrap();

    let global = module.global_variables.iter().next().unwrap().0;
    assert_eq!(
        info.get_entry_point(0)[global],
        naga::valid::GlobalUse::QUERY
    );
}

#[test]
fn global_use_array_index() {
    let source = "
@group(0) @binding(0)
var<storage, read_write> global: array<f32>;

@compute @workgroup_size(64)
fn main() {
    let used = &global[0];
}
    ";

    let module = naga::front::wgsl::parse_str(source).expect("module should parse");
    let info = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .unwrap();

    let global = module.global_variables.iter().next().unwrap().0;
    assert_eq!(
        info.get_entry_point(0)[global],
        naga::valid::GlobalUse::QUERY
    );
}

#[test]
fn global_use_phony() {
    let source = "
@group(0) @binding(0)
var<storage, read_write> global: u32;

@compute @workgroup_size(64)
fn main() {
    _ = &global;
}
    ";

    let module = naga::front::wgsl::parse_str(source).expect("module should parse");
    let info = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .unwrap();

    let global = module.global_variables.iter().next().unwrap().0;
    assert_eq!(
        info.get_entry_point(0)[global],
        naga::valid::GlobalUse::QUERY
    );
}

#[test]
fn global_use_unreachable() {
    // We should allow statements after `return`, and such statements should
    // still contribute to global usage. (Unreachable statements should not
    // contribute to uniformity analysis, but there are multiple issues with
    // the current implementation of uniformity analysis, see #4369.)

    let source = "
@group(0) @binding(0)
var<storage, read_write> global: u32;

@compute @workgroup_size(64)
fn main() {
    var used: u32;
    return;
    used = global;
}
    ";

    let module = naga::front::wgsl::parse_str(source).expect("module should parse");
    let mut validator = valid::Validator::new(Default::default(), valid::Capabilities::all());
    let info = validator.validate(&module).unwrap();

    let global = module.global_variables.iter().next().unwrap().0;
    assert_eq!(
        info.get_entry_point(0)[global],
        naga::valid::GlobalUse::READ,
    );
}

/// Parse and validate the module defined in `source`.
///
/// Panics if unsuccessful.
fn parse_validate(source: &str) -> (Module, ModuleInfo) {
    let module = naga::front::wgsl::parse_str(source).expect("module should parse");
    let info = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .unwrap();
    (module, info)
}

/// Helper for `process_overrides` tests.
///
/// The goal of these tests is to verify that `process_overrides` accepts cases
/// where all necessary overrides are specified (even if some unnecessary ones
/// are not), and does not accept cases where necessary overrides are missing.
/// "Necessary" means that the override is referenced in some way by some
/// function reachable from the specified entry point.
///
/// Each test passes a source snippet containing a compute entry point `used`
/// that makes use of the override `ov` in some way. We augment that with (1)
/// the definition of `ov` and (2) a dummy entrypoint that does not use the
/// override, and then test the matrix of (specified or not) x (used or not).
///
/// The optional `unused_body` can introduce additional objects to the module,
/// to verify that they are adjusted correctly by compaction.
fn override_test(test_case: &str, unused_body: Option<&str>) {
    use hashbrown::HashMap;
    use naga::back::pipeline_constants::PipelineConstantError;

    let source = [
        "override ov: u32;\n",
        test_case,
        "@compute @workgroup_size(64)
fn unused() {
",
        unused_body.unwrap_or_default(),
        "}
",
    ]
    .concat();
    let (module, info) = parse_validate(&source);

    let overrides = HashMap::from([(String::from("ov"), 1.)]);

    // Can translate `unused` with or without the override
    naga::back::pipeline_constants::process_overrides(
        &module,
        &info,
        Some((ir::ShaderStage::Compute, "unused")),
        &HashMap::new(),
    )
    .unwrap();
    naga::back::pipeline_constants::process_overrides(
        &module,
        &info,
        Some((ir::ShaderStage::Compute, "unused")),
        &overrides,
    )
    .unwrap();

    // Cannot translate `used` without the override
    let err = naga::back::pipeline_constants::process_overrides(
        &module,
        &info,
        Some((ir::ShaderStage::Compute, "used")),
        &HashMap::new(),
    )
    .unwrap_err();
    assert!(matches!(err, PipelineConstantError::MissingValue(name) if name == "ov"));

    // Can translate `used` if the override is specified
    naga::back::pipeline_constants::process_overrides(
        &module,
        &info,
        Some((ir::ShaderStage::Compute, "used")),
        &overrides,
    )
    .unwrap();
}

#[test]
fn override_in_workgroup_size() {
    override_test(
        "
@compute @workgroup_size(ov)
fn used() {
}
",
        None,
    );
}

#[test]
fn override_in_workgroup_size_nested() {
    // Initializer for override used in workgroup size refers to another
    // override.
    override_test(
        "
override ov2: u32 = ov + 5;

@compute @workgroup_size(ov2)
fn used() {
}
",
        None,
    );
}

#[test]
fn override_in_function() {
    override_test(
        "
fn foo() -> u32 {
    return ov;
}

@compute @workgroup_size(64)
fn used() {
    foo();
}
",
        None,
    );
}

#[test]
fn override_in_entrypoint() {
    override_test(
        "
fn foo() -> u32 {
    return ov;
}

@compute @workgroup_size(64)
fn used() {
    foo();
}
",
        None,
    );
}

#[test]
fn override_in_array_size() {
    override_test(
        "
var<workgroup> arr: array<u32, ov>;

@compute @workgroup_size(64)
fn used() {
    _ = arr[5];
}
",
        None,
    );
}

#[test]
fn override_in_global_init() {
    override_test(
        "
var<private> foo: u32 = ov;

@compute @workgroup_size(64)
fn used() {
    _ = foo;
}
",
        None,
    );
}

#[test]
fn override_with_multiple_globals() {
    // Test that when compaction of the `unused` entrypoint removes `arr1`, the
    // handle to `arr2` is adjusted correctly.
    override_test(
        "
var<workgroup> arr1: array<u32, ov>;
var<workgroup> arr2: array<u32, 4>;

@compute @workgroup_size(64)
fn used() {
    _ = arr1[5];
}
",
        Some("_ = arr2[3];"),
    );
}

/// Expects parsing `input` to succeed and its validation to fail with error equal to `snapshot`.
#[track_caller]
fn check_wgsl_validation_error_message(input: &str, snapshot: &str) {
    let module = naga::front::wgsl::parse_str(input).unwrap();
    let err = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .expect_err("module should be invalid")
        .emit_to_string(input);
    if err != snapshot {
        for diff in diff::lines(snapshot, &err) {
            match diff {
                diff::Result::Left(l) => println!("-{l}"),
                diff::Result::Both(l, _) => println!(" {l}"),
                diff::Result::Right(r) => println!("+{r}"),
            }
        }
        panic!("Error does not match the expected snapshot");
    }
}

#[test]
fn image_store_type_mismatch() {
    check_wgsl_validation_error_message(
        r#"
@group(0) @binding(0)
var input_texture: texture_depth_2d;
@group(0) @binding(1)
var input_sampler: sampler;
@group(0) @binding(2)
var output_texture: texture_storage_2d<r32float,write>;

@compute @workgroup_size(1, 1)
fn main() {
    let d: vec4<f32> = textureGather(input_texture, input_sampler, vec2f(0.0));
    let min_d = min(min(d[0], d[1]), min(d[2], d[3]));
    textureStore(output_texture, vec2u(1), min_d);
}
"#,
        r#"error: Entry point main at Compute is invalid
   ┌─ wgsl:12:17
   │
12 │     let min_d = min(min(d[0], d[1]), min(d[2], d[3]));
   │                 ^^^ this value is of type Scalar(Scalar { kind: Float, width: 4 })
13 │     textureStore(output_texture, vec2u(1), min_d);
   │     ^^^^^^^^^^^^ expects a value argument of type Vector { size: Quad, scalar: Scalar { kind: Float, width: 4 } }
   │
   = Image store value parameter type mismatch

"#,
    );
}

#[test]
fn unexpected_task_payload() {
    let mut test_spans = TestSpanGenerator::default();
    let mut module = Module::default();

    let ty_payload = module.types.insert(
        ir::Type {
            name: Some("u32".into()),
            inner: ir::TypeInner::Scalar(naga::Scalar::U32),
        },
        test_spans.next(),
    );

    let err_span = test_spans.next();
    let payload_handle = module.global_variables.append(
        ir::GlobalVariable {
            name: Some("task_payload".into()),
            space: ir::AddressSpace::TaskPayload,
            binding: None,
            ty: ty_payload,
            init: None,
            memory_decorations: ir::MemoryDecorations::empty(),
        },
        err_span,
    );

    let entry_point = ir::EntryPoint {
        name: "main".into(),
        stage: ir::ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: ir::Function::default(),
        mesh_info: None,
        task_payload: Some(payload_handle), // invalid for compute stage
        incoming_ray_payload: None,
    };
    module.entry_points.push(entry_point);

    let err = expect_validation_error_with_span(
        &module,
        ValidationFlags::default(),
        Capabilities::MESH_SHADER,
        err_span,
    );

    assert!(matches!(
        err,
        valid::ValidationError::EntryPoint {
            source: valid::EntryPointError::UnexpectedTaskPayload,
            ..
        }
    ));
}

#[test]
fn coherent_requires_capability() {
    let module = naga::front::wgsl::parse_str(
        "struct S { x: u32 }
         @group(0) @binding(0) @coherent var<storage, read_write> buf: S;",
    )
    .expect("module should parse");

    let err = valid::Validator::new(ValidationFlags::default(), Capabilities::empty())
        .validate(&module)
        .expect_err("should fail without capability");
    assert!(matches!(
        err.into_inner(),
        valid::ValidationError::GlobalVariable {
            source: valid::GlobalVariableError::CoherentNotSupported,
            ..
        }
    ));

    let result = valid::Validator::new(
        ValidationFlags::default(),
        Capabilities::MEMORY_DECORATION_COHERENT,
    )
    .validate(&module);
    assert!(result.is_ok(), "should succeed with capability: {result:?}");
}

#[test]
fn volatile_requires_capability() {
    let module = naga::front::wgsl::parse_str(
        "struct S { x: u32 }
         @group(0) @binding(0) @volatile var<storage, read_write> buf: S;",
    )
    .expect("module should parse");

    let err = valid::Validator::new(ValidationFlags::default(), Capabilities::empty())
        .validate(&module)
        .expect_err("should fail without capability");
    assert!(matches!(
        err.into_inner(),
        valid::ValidationError::GlobalVariable {
            source: valid::GlobalVariableError::VolatileNotSupported,
            ..
        }
    ));

    let result = valid::Validator::new(
        ValidationFlags::default(),
        Capabilities::MEMORY_DECORATION_VOLATILE,
    )
    .validate(&module);
    assert!(result.is_ok(), "should succeed with capability: {result:?}");
}

#[test]
fn memory_decorations_require_storage_address_space() {
    let module = naga::front::wgsl::parse_str("@coherent var<workgroup> wg: array<u32, 4>;")
        .expect("module should parse");

    let err = valid::Validator::new(
        ValidationFlags::default(),
        Capabilities::MEMORY_DECORATION_COHERENT | Capabilities::MEMORY_DECORATION_VOLATILE,
    )
    .validate(&module)
    .expect_err("should fail on non-storage address space");
    assert!(matches!(
        err.into_inner(),
        valid::ValidationError::GlobalVariable {
            source: valid::GlobalVariableError::InvalidMemoryDecorationsAddressSpace,
            ..
        }
    ));
}

/// Naga validation should permit multiple entry points to have the same name,
/// as long as they are for distinct stages.
///
/// WGSL does not permit conflicting names; this is a case where Naga IR is
/// looser than WGSL.
#[test]
fn entry_points_distinguished_by_stage() {
    let mut test_spans = TestSpanGenerator::default();
    let mut module = Module::default();

    let ty_vec4f = module.types.insert(
        ir::Type {
            name: Some("vec4f".to_string()),
            inner: ir::TypeInner::Vector {
                size: ir::VectorSize::Quad,
                scalar: ir::Scalar::F32,
            },
        },
        test_spans.next(),
    );

    let vertex_function = ir::Function {
        name: Some("non_unique_name".into()),
        result: Some(ir::FunctionResult {
            ty: ty_vec4f,
            binding: Some(ir::Binding::BuiltIn(ir::BuiltIn::Position {
                invariant: false,
            })),
        }),
        ..ir::Function::default()
    };
    module.entry_points.push(ir::EntryPoint {
        name: "non_unique_name".into(),
        stage: ir::ShaderStage::Vertex,
        early_depth_test: None,
        workgroup_size: [0, 0, 0],
        workgroup_size_overrides: None,
        function: vertex_function,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    module.entry_points.push(ir::EntryPoint {
        name: "non_unique_name".into(),
        stage: ir::ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: ir::Function::default(),
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    valid::Validator::new(
        valid::ValidationFlags::default(),
        valid::Capabilities::default(),
    )
    .validate(&module)
    .expect("module should be valid");
}

/// Naga validation should not allow a `Module` to have multiple entry points
/// with the same name and the same stage.
#[test]
fn entry_points_share_name() {
    let mut module = Module::default();

    module.entry_points.push(ir::EntryPoint {
        name: "non_unique_name".into(),
        stage: ir::ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: ir::Function::default(),
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    module.entry_points.push(ir::EntryPoint {
        name: "non_unique_name".into(),
        stage: ir::ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: ir::Function::default(),
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    let err = valid::Validator::new(
        valid::ValidationFlags::default(),
        valid::Capabilities::default(),
    )
    .validate(&module)
    .expect_err("module should be invalid");

    assert!(matches!(
        err.into_inner(),
        valid::ValidationError::EntryPoint {
            source: valid::EntryPointError::Conflict,
            ..
        }
    ));
}

/// Naga validation should permit a `Module` to have multiple non-entry-point
/// functions with the same name.
///
/// WGSL does not allow this, but Naga IR does: it always refers to functions by
/// handle, so the names aren't actually needed to interpret the module's
/// contents.
#[test]
fn functions_share_name() {
    let mut test_spans = TestSpanGenerator::default();
    let mut module = Module::default();

    module.functions.append(
        ir::Function {
            name: Some("non_unique_name".into()),
            result: None,
            ..ir::Function::default()
        },
        test_spans.next(),
    );

    module.functions.append(
        ir::Function {
            name: Some("non_unique_name".into()),
            result: None,
            ..ir::Function::default()
        },
        test_spans.next(),
    );

    valid::Validator::new(
        valid::ValidationFlags::default(),
        valid::Capabilities::default(),
    )
    .validate(&module)
    .expect("module should be valid");
}

/// Walk `words` instruction by instruction, using each instruction header's word count, and check
/// that the walk lands exactly on the end of the module.
#[track_caller]
fn assert_spv_instruction_lengths_consistent(words: &[u32]) {
    const HEADER_WORDS: usize = 5;

    let mut offset = HEADER_WORDS;
    while offset < words.len() {
        let word_count = (words[offset] >> 16) as usize;
        assert_ne!(word_count, 0, "instruction at word {offset} has no length");
        offset += word_count;
    }
    assert_eq!(
        offset,
        words.len(),
        "instruction lengths overrun the module"
    );
}

/// NOTE: `OpEntryPoint` spends three words on its header, execution model, and function id. The
/// nul-terminated name must fit in what remains.
const LONGEST_SPV_ENTRY_POINT_NAME_LEN: usize = (u16::MAX as usize - 3) * 4 - 1;

fn write_spv_with_entry_point_name_len(name_len: usize) -> Vec<u32> {
    let name = "e".repeat(name_len);
    let source = format!("@compute @workgroup_size(1) fn {name}() {{}}");

    let module = naga::front::wgsl::parse_str(&source).unwrap();
    let info = naga::valid::Validator::new(Default::default(), Default::default())
        .validate(&module)
        .unwrap();

    naga::back::spv::write_vec(&module, &info, &Default::default(), None).unwrap()
}

/// Ensure we behave when entry-point name is at its limit.
#[test]
fn spv_longest_entry_point_name() {
    let words = write_spv_with_entry_point_name_len(LONGEST_SPV_ENTRY_POINT_NAME_LEN);
    assert_spv_instruction_lengths_consistent(&words);
}

/// Ensure we panic when an entry-point name is too long for `OpEntryPoint`.
#[test]
#[should_panic(
    expected = "EntryPoint instruction is 65536 words long, but SPIR-V instructions are limited to 65535 words"
)]
fn spv_entry_point_name_too_long() {
    write_spv_with_entry_point_name_len(LONGEST_SPV_ENTRY_POINT_NAME_LEN + 1);
}

/// The inlined size of an entry point counts only the functions it calls. The
/// validator accepts an entry point that fails `check_inlined_size`.
#[test]
fn inlined_size() {
    // Each `levelN` calls `levelN-1` twice, so the inlined size of `level63`
    // is more than 2^64.
    let mut source = String::from("fn level0(p: ptr<function, f32>) { *p += 1.0; }\n");
    for i in 1..64 {
        let prev = i - 1;
        source +=
            &format!("fn level{i}(p: ptr<function, f32>) {{ level{prev}(p); level{prev}(p); }}\n");
    }
    source += "@compute @workgroup_size(1) fn small() { var x = 0.0; level4(&x); }\n";
    source += "@compute @workgroup_size(1) fn big() { var x = 0.0; level63(&x); }\n";

    let module = naga::front::wgsl::parse_str(&source).unwrap();
    let info = valid::Validator::new(ValidationFlags::all(), Capabilities::default())
        .validate(&module)
        .unwrap();
    assert_eq!(module.entry_points[0].name, "small");
    assert_eq!(info.get_entry_point(0).check_inlined_size(), Ok(()));
    assert_eq!(
        info.get_entry_point(1).check_inlined_size(),
        Err(valid::InlinedSizeError)
    );
}

#[test]
fn cooperative_matrix_configurations_come_from_the_caller() {
    fn validate(
        configurations: Option<&[valid::CooperativeMatrixConfiguration]>,
        body: &str,
    ) -> Result<valid::ModuleInfo, Box<naga::WithSpan<valid::ValidationError>>> {
        let module = naga::front::wgsl::parse_str(&format!(
            "enable f16;
             enable wgpu_cooperative_matrix;
             @compute @workgroup_size(32)
             fn main() {{ {body} }}"
        ))
        .unwrap();
        let mut validator = valid::Validator::new(
            ValidationFlags::default(),
            Capabilities::COOPERATIVE_MATRIX | Capabilities::SHADER_FLOAT16,
        );
        if let Some(configurations) = configurations {
            validator.cooperative_matrix_configurations(configurations.iter().copied());
        }
        validator.validate(&module)
    }
    let unsupported_type = |result: Result<_, Box<naga::WithSpan<valid::ValidationError>>>| {
        matches!(
            result.unwrap_err().as_inner(),
            valid::ValidationError::Type {
                source: valid::TypeError::UnsupportedCooperativeMatrixType { .. },
                ..
            }
        )
    };

    validate(None, "var a: coop_mat16x8<f32, A>;").expect("no restriction by default");
    assert!(unsupported_type(validate(
        Some(&[]),
        "var a: coop_mat8x8<f32, A>;"
    )));

    // M=8, N=16, K=16: A is `coop_mat16x8`, B is `coop_mat16x16`, C is `coop_mat16x8`.
    let rectangular = [valid::CooperativeMatrixConfiguration {
        m: 8,
        n: 16,
        k: 16,
        ab_scalar: naga::Scalar::F16,
        c_scalar: naga::Scalar::F32,
    }];
    for ty in [
        "coop_mat16x8<f16, A>",
        "coop_mat16x16<f16, B>",
        "coop_mat16x8<f32, C>",
    ] {
        validate(Some(&rectangular), &format!("var a: {ty};")).expect(ty);
    }
    for ty in [
        // Wrong shape, wrong role, and wrong component type.
        "coop_mat8x16<f16, A>",
        "coop_mat16x16<f16, A>",
        "coop_mat16x8<f32, A>",
        "coop_mat16x8<f16, C>",
    ] {
        assert!(
            unsupported_type(validate(Some(&rectangular), &format!("var a: {ty};"))),
            "{ty}"
        );
    }

    fn multiply_add(a: &str, b: &str, c: &str) -> String {
        format!(
            "var a: {a};
             var b: {b};
             var c: {c};
             c = coopMultiplyAdd(a, b, c);"
        )
    }
    let unsupported_configuration = |result: Result<_, Box<naga::WithSpan<_>>>| {
        matches!(
            result.unwrap_err().as_inner(),
            valid::ValidationError::EntryPoint {
                source: valid::EntryPointError::Function(valid::FunctionError::Expression {
                    source: valid::ExpressionError::UnsupportedCooperativeConfiguration(_),
                    ..
                }),
                ..
            }
        )
    };
    validate(
        Some(&rectangular),
        &multiply_add(
            "coop_mat16x8<f16, A>",
            "coop_mat16x16<f16, B>",
            "coop_mat16x8<f32, C>",
        ),
    )
    .expect("M=8, N=16, K=16");

    // These three have the A, B and C types of M=8, N=16, K=16 between them.
    let others = [[8, 8, 16], [16, 16, 16], [8, 16, 8]].map(|[m, n, k]| {
        valid::CooperativeMatrixConfiguration {
            m,
            n,
            k,
            ..rectangular[0]
        }
    });
    assert!(unsupported_configuration(validate(
        Some(&others),
        &multiply_add(
            "coop_mat16x8<f16, A>",
            "coop_mat16x16<f16, B>",
            "coop_mat16x8<f32, C>",
        ),
    )));

    // The component type of a load comes from the pointer.
    let validate_load = |pointee| {
        let module = naga::front::wgsl::parse_str(&format!(
            "enable f16;
             enable wgpu_cooperative_matrix;
             var<workgroup> data: array<{pointee}, 256>;
             @compute @workgroup_size(32)
             fn main() {{
                 let a = coopLoad<coop_mat16x8<f16, A>>(&data[0]);
             }}"
        ))
        .unwrap();
        let mut validator = valid::Validator::new(
            ValidationFlags::default(),
            Capabilities::COOPERATIVE_MATRIX | Capabilities::SHADER_FLOAT16,
        );
        validator.cooperative_matrix_configurations(rectangular.iter().copied());
        validator.validate(&module)
    };
    validate_load("f16").expect("f16 load");
    let err = validate_load("f32").unwrap_err();
    assert!(matches!(
        err.as_inner(),
        valid::ValidationError::EntryPoint {
            source: valid::EntryPointError::Function(valid::FunctionError::Expression {
                source: valid::ExpressionError::InvalidCooperativeLoadType(
                    valid::TypeError::UnsupportedCooperativeMatrixType { .. }
                ),
                ..
            }),
            ..
        }
    ));

    // Each type is part of a configuration, but the three types are not one configuration.
    let square = [naga::Scalar::F16, naga::Scalar::F32].map(|scalar| {
        valid::CooperativeMatrixConfiguration {
            m: 8,
            n: 8,
            k: 8,
            ab_scalar: scalar,
            c_scalar: scalar,
        }
    });
    let square_multiply_add = |ab, c| {
        multiply_add(
            &format!("coop_mat8x8<{ab}, A>"),
            &format!("coop_mat8x8<{ab}, B>"),
            &format!("coop_mat8x8<{c}, C>"),
        )
    };
    validate(Some(&square), &square_multiply_add("f16", "f16")).expect("f16 configuration");
    assert!(unsupported_configuration(validate(
        Some(&square),
        &square_multiply_add("f16", "f32"),
    )));
}

mod cooperative_matrix {
    use super::*;
    use ir::{
        AddressSpace, CooperativeData, CooperativeRole, CooperativeSize, Literal, Statement, Type,
        TypeInner,
    };
    use naga::{Handle, Range};
    use valid::{
        EntryPointError, ExpressionError as Ee, FunctionError as Fe, ValidationError as Ve,
    };

    const ALL: ValidationFlags = ValidationFlags::all();
    const COOP: Capabilities = Capabilities::COOPERATIVE_MATRIX;
    const L8: Literal = Literal::U32(8);
    const S8: Expression = Expression::Literal(L8);

    fn add_ty(m: &mut Module, inner: TypeInner) -> Handle<Type> {
        m.types
            .insert(Type { name: None, inner }, Default::default())
    }

    fn coop_mat8x8(scalar: Scalar) -> TypeInner {
        TypeInner::CooperativeMatrix {
            columns: CooperativeSize::Eight,
            rows: CooperativeSize::Eight,
            scalar,
            role: CooperativeRole::C,
        }
    }

    fn push_expr(f: &mut Function, expr: Expression) -> Handle<Expression> {
        f.expressions.append(expr, Default::default())
    }

    fn emit_expr(f: &mut Function, expr: Expression) -> Handle<Expression> {
        let h = push_expr(f, expr);
        f.body.push(
            Statement::Emit(Range::new_from_bounds(h, h)),
            Default::default(),
        );
        h
    }

    fn coop_data(pointer: Handle<Expression>, stride: Handle<Expression>) -> CooperativeData {
        CooperativeData {
            pointer,
            stride,
            row_major: true,
        }
    }

    fn coop_load(pointer: Handle<Expression>, stride: Handle<Expression>) -> Expression {
        Expression::CooperativeLoad {
            columns: CooperativeSize::Eight,
            rows: CooperativeSize::Eight,
            role: CooperativeRole::C,
            data: coop_data(pointer, stride),
        }
    }

    fn push_coop_store(f: &mut Function, target: Handle<Expression>, data: CooperativeData) {
        f.body.push(
            Statement::CooperativeStore { target, data },
            Default::default(),
        );
    }

    fn compute_entry_point(function: Function) -> ir::EntryPoint {
        ir::EntryPoint {
            name: "main".into(),
            stage: ir::ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: [32, 1, 1],
            workgroup_size_overrides: None,
            function,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        }
    }

    fn parse_coop_wgsl(src: &str) -> Module {
        naga::front::wgsl::parse_str(&format!("enable wgpu_cooperative_matrix;\n{src}")).unwrap()
    }

    fn validate_ok(m: &Module, caps: Capabilities) -> ModuleInfo {
        valid::Validator::new(ALL, caps).validate(m).unwrap()
    }

    fn validate_err(m: &Module, flags: ValidationFlags, caps: Capabilities) -> Ve {
        valid::Validator::new(flags, caps)
            .validate(m)
            .expect_err("expected validation error")
            .into_inner()
    }

    fn ep_fn_err(m: &Module, flags: ValidationFlags, caps: Capabilities) -> Fe {
        match validate_err(m, flags, caps) {
            Ve::EntryPoint {
                source: EntryPointError::Function(err),
                ..
            } => err,
            other => panic!("expected EntryPoint FunctionError, got {other:?}"),
        }
    }

    fn ep_expr_err(m: &Module, flags: ValidationFlags, caps: Capabilities) -> Ee {
        match ep_fn_err(m, flags, caps) {
            Fe::Expression { source, .. } => source,
            other => panic!("expected ExpressionError, got {other:?}"),
        }
    }

    /// Compute module with `var<space> buf: array<element_ty, 64>` and no `CooperativeMatrix`
    /// in `module.types`. Passes the emitted element pointer `&buf[0]` (`body[0]`) to `build`.
    fn coop_ep(
        element_ty: TypeInner,
        space: AddressSpace,
        build: impl FnOnce(&mut Module, &mut Function, Handle<Expression>),
    ) -> Module {
        let mut m = Module::default();
        let stride = element_ty.size(m.to_ctx());
        let elem = add_ty(&mut m, element_ty);
        let arr = add_ty(
            &mut m,
            TypeInner::Array {
                base: elem,
                size: ir::ArraySize::Constant(core::num::NonZeroU32::new(64).unwrap()),
                stride,
            },
        );
        let binding =
            matches!(space, AddressSpace::Storage { .. }).then_some(ir::ResourceBinding {
                group: 0,
                binding: 0,
            });
        let global = m.global_variables.append(
            ir::GlobalVariable {
                name: Some("buf".into()),
                space,
                binding,
                ty: arr,
                init: None,
                memory_decorations: ir::MemoryDecorations::empty(),
            },
            Default::default(),
        );
        let mut f = Function::default();
        let base = push_expr(&mut f, Expression::GlobalVariable(global));
        let ptr = emit_expr(&mut f, Expression::AccessIndex { base, index: 0 });
        build(&mut m, &mut f, ptr);
        m.entry_points.push(compute_entry_point(f));
        m
    }

    fn make_coop_ir(
        element_ty: TypeInner,
        space: AddressSpace,
        load_stride: Literal,
        store_stride: Option<Literal>,
    ) -> Module {
        coop_ep(element_ty, space, |_m, f, ptr| {
            let load_s = push_expr(f, Expression::Literal(load_stride));
            let store_s = store_stride.map(|s| push_expr(f, Expression::Literal(s)));
            let load = emit_expr(f, coop_load(ptr, load_s));
            if let Some(stride) = store_s {
                push_coop_store(f, load, coop_data(ptr, stride));
            }
        })
    }

    #[test]
    fn width_capabilities_and_mul() {
        use valid::{TypeError as Te, WidthError as We};

        let make_ty_mod = |scalar| {
            let mut m = Module::default();
            let ty = add_ty(&mut m, coop_mat8x8(scalar));
            (m, ty)
        };
        let ty_err = |scalar, caps| match validate_err(&make_ty_mod(scalar).0, ALL, caps) {
            Ve::Type { source, .. } => source,
            other => panic!("expected TypeError, got {other:?}"),
        };

        // Scalar width/capability checks and `!HOST_SHAREABLE` on `TypeInner::CooperativeMatrix`.
        assert!(matches!(
            ty_err(Scalar::F16, COOP),
            Te::WidthError(We::MissingCapability {
                name: "f16",
                flag: "FLOAT16",
            })
        ));
        let (f16_mod, f16_ty) = make_ty_mod(Scalar::F16);
        assert!(
            !validate_ok(&f16_mod, COOP | Capabilities::SHADER_FLOAT16)[f16_ty]
                .contains(valid::TypeFlags::HOST_SHAREABLE)
        );
        assert!(matches!(
            ty_err(Scalar::F64, COOP),
            Te::WidthError(We::MissingCapability {
                name: "f64",
                flag: "FLOAT64",
            })
        ));
        assert!(matches!(
            ty_err(Scalar::F64, COOP | Capabilities::FLOAT64),
            Te::WidthError(We::Invalid(ir::ScalarKind::Float, 8))
        ));
        assert!(matches!(
            ty_err(Scalar::I32, COOP),
            Te::MatrixElementNotFloat
        ));

        // Inferred cooperative ops with no `CooperativeMatrix` in `module.types` enforce
        // `COOPERATIVE_MATRIX` and scalar rules.
        let wg_coop = |s, store: bool| {
            make_coop_ir(
                TypeInner::Scalar(s),
                AddressSpace::WorkGroup,
                L8,
                store.then_some(L8),
            )
        };
        assert!(matches!(
            ep_expr_err(
                &wg_coop(Scalar::F16, false),
                ALL,
                Capabilities::SHADER_FLOAT16
            ),
            Ee::MissingCapabilities(COOP)
        ));
        assert!(matches!(
            ep_expr_err(
                &wg_coop(Scalar::F64, false),
                ALL,
                COOP | Capabilities::FLOAT64
            ),
            Ee::InvalidCooperativeLoadType(Te::WidthError(We::Invalid(ir::ScalarKind::Float, 8)))
        ));

        let mut bare_fma = Module::default();
        let mut fma_fn = Function::default();
        let lit = push_expr(&mut fma_fn, Expression::Literal(Literal::F32(1.0)));
        push_expr(
            &mut fma_fn,
            Expression::CooperativeMultiplyAdd {
                a: lit,
                b: lit,
                c: lit,
            },
        );
        bare_fma.entry_points.push(compute_entry_point(fma_fn));
        assert!(matches!(
            ep_expr_err(&bare_fma, ALL, Capabilities::empty()),
            Ee::MissingCapabilities(COOP)
        ));
        assert!(matches!(
            ep_fn_err(
                &wg_coop(Scalar::F32, true),
                ALL - ValidationFlags::EXPRESSIONS,
                Capabilities::empty()
            ),
            Fe::MissingCapability(COOP)
        ));

        // `ResolveContext::resolve` rejects `CooperativeMatrix * CooperativeMatrix` even with `!EXPRESSIONS`.
        let mut mul_mod = wg_coop(Scalar::F32, false);
        let ep_fn = &mut mul_mod.entry_points[0].function;
        let load_h = ep_fn.expressions.iter().next_back().unwrap().0;
        push_expr(
            ep_fn,
            Expression::Binary {
                op: ir::BinaryOperator::Multiply,
                left: load_h,
                right: load_h,
            },
        );
        assert!(matches!(
            ep_expr_err(&mul_mod, ValidationFlags::empty(), COOP),
            Ee::Type(naga::proc::ResolveError::IncompatibleOperands(_))
        ));
    }

    #[test]
    fn global_address_spaces() {
        let caps = COOP | Capabilities::IMMEDIATES | Capabilities::MESH_SHADER;
        let rw_storage = AddressSpace::Storage {
            access: ir::StorageAccess::LOAD | ir::StorageAccess::STORE,
        };
        let spaces = [
            ("var<workgroup>", AddressSpace::WorkGroup),
            ("@group(0) @binding(0) var<storage, read_write>", rw_storage),
            ("@group(0) @binding(0) var<uniform>", AddressSpace::Uniform),
            ("var<immediate>", AddressSpace::Immediate),
            ("var<task_payload>", AddressSpace::TaskPayload),
        ];
        // Globals containing cooperative matrices (direct, 2-field struct, or array) are `Private`-only.
        for (pre, ty) in [
            ("", "coop_mat8x8<f32, C>"),
            ("struct S { x: f32, m: coop_mat8x8<f32, C> }", "S"),
            ("", "array<coop_mat8x8<f32, C>, 2>"),
        ] {
            let ok_mod = parse_coop_wgsl(&format!("{pre} var<private> g: {ty};"));
            validate_ok(&ok_mod, caps);
            for (decl, space) in spaces {
                let m = parse_coop_wgsl(&format!("enable wgpu_mesh_shader; {pre} {decl} g: {ty};"));
                assert!(
                    matches!(
                        validate_err(&m, ALL, caps),
                        Ve::GlobalVariable {
                            source: valid::GlobalVariableError::InvalidType(s),
                            ..
                        } if s == space
                    ),
                    "expected InvalidType for {decl} ({ty})"
                );
            }
        }
    }

    #[test]
    fn data_pointer_provenance_and_scope() {
        let wgsl_main = |decl: &str, body: &str| {
            parse_coop_wgsl(&format!(
                "{decl} @compute @workgroup_size(32) fn main() {{ {body} }}"
            ))
        };

        // Valid `Storage`/`WorkGroup` scalar, vector, struct-member, dynamic 2D array pointers,
        // zero/signed strides, and runtime `coopStore` operands in WGSL.
        validate_ok(
            &parse_coop_wgsl(
                "struct Wrap { data: array<f32> }
                 @group(0) @binding(0) var<storage, read_write> w: Wrap;
                 @group(0) @binding(1) var<storage, read_write> vbuf: array<vec4<f32>>;
                 var<workgroup> grid: array<array<f32, 64>, 2>;
                 var<workgroup> wg_vec: array<vec4<f32>, 16>;
                 @compute @workgroup_size(32)
                 fn main(@builtin(local_invocation_index) idx: u32) {
                     let a = coopLoad<coop_mat8x8<f32, A>>(&w.data[0], 0u);
                     let b = coopLoad<coop_mat8x8<f32, B>>(&vbuf[0], 0i);
                     let c = coopLoad<coop_mat8x8<f32, C>>(&grid[idx][0], 8u);
                     let v = coopLoad<coop_mat8x8<f32, C>>(&wg_vec[0], 8u);
                     let acc = coopMultiplyAdd(a, b, c + v);
                     coopStore(acc, &w.data[idx], idx + 8u);
                     coopStore(acc, &wg_vec[0], 8i);
                 }",
            ),
            COOP,
        );

        // Invalid load pointers expressible in WGSL (address spaces, non-arrays, `ValuePointer`).
        for (decl, pre, ptr) in [
            ("var<private> d: array<f32, 64>;", "", "&d[0]"),
            (
                "@group(0) @binding(0) var<uniform> d: array<vec4<f32>, 16>;",
                "",
                "&d[0]",
            ),
            ("", "var d: array<f32, 64>;", "&d[0]"),
            ("var<workgroup> d: f32;", "", "&d"),
            (
                "struct S { x: f32 } @group(0) @binding(0) var<storage, read_write> s: S;",
                "",
                "&s.x",
            ),
            ("var<workgroup> d: mat4x4<f32>;", "", "&d[0]"),
        ] {
            let m = wgsl_main(
                decl,
                &format!("{pre} let _m = coopLoad<coop_mat8x8<f32, C>>({ptr});"),
            );
            assert!(
                matches!(ep_expr_err(&m, ALL, COOP), Ee::InvalidPointerType(_)),
                "{decl} {ptr}"
            );
        }

        // Store into read-only storage -> `InvalidStorePointer`.
        let ro_store = wgsl_main(
            "@group(0) @binding(0) var<storage, read> d: array<f32>;",
            "let m = coopLoad<coop_mat8x8<f32, C>>(&d[0], 8u); coopStore(m, &d[0], 8u);",
        );
        assert!(matches!(
            ep_fn_err(&ro_store, ALL, COOP),
            Fe::InvalidStorePointer(_)
        ));

        // Invalid store pointers -> `InvalidCooperativeDataPointer` (scalar mismatch, matrix, private).
        for decl in [
            "var<workgroup> d: array<u32, 64>;",
            "var<workgroup> d: array<mat4x4<f32>, 64>;",
            "var<private> d: array<f32, 64>;",
        ] {
            let m = wgsl_main(decl, "coopStore(coop_mat8x8<f32, C>(), &d[0], 8u);");
            assert!(
                matches!(
                    ep_fn_err(&m, ALL, COOP),
                    Fe::InvalidCooperativeDataPointer(_)
                ),
                "{decl}"
            );
        }

        // `CooperativeStore` rejects un-emitted `data.pointer` and `data.stride` (`NotInScope`).
        let mut expected_handles = None;
        let scope_base = coop_ep(
            TypeInner::Scalar(Scalar::F32),
            AddressSpace::WorkGroup,
            |m, f, ptr| {
                let mat_ty = add_ty(m, coop_mat8x8(Scalar::F32));
                let lit = push_expr(f, S8);
                let zero = push_expr(f, Expression::ZeroValue(mat_ty));
                let stride = emit_expr(
                    f,
                    Expression::Binary {
                        op: ir::BinaryOperator::Add,
                        left: lit,
                        right: lit,
                    },
                );
                push_coop_store(f, zero, coop_data(ptr, stride));
                expected_handles = Some([ptr, stride]);
            },
        );
        let [ptr_h, stride_h] = expected_handles.unwrap();
        for (cull, expected) in [(0..1, ptr_h), (1..2, stride_h)] {
            let mut m = scope_base.clone();
            m.entry_points[0].function.body.cull(cull);
            assert!(matches!(
                ep_fn_err(&m, ALL, COOP),
                Fe::Expression { handle, source: Ee::NotInScope } if handle == expected
            ));
        }

        // Raw-IR-only invalid load pointers: empty storage access, matrix pointee, non-global root.
        let load_ir = |ty, space| make_coop_ir(ty, space, L8, None);
        assert!(matches!(
            ep_expr_err(
                &load_ir(
                    TypeInner::Scalar(Scalar::F32),
                    AddressSpace::Storage {
                        access: ir::StorageAccess::empty(),
                    },
                ),
                ALL,
                COOP,
            ),
            Ee::InvalidPointerType(_)
        ));
        assert!(matches!(
            ep_expr_err(
                &load_ir(
                    TypeInner::Matrix {
                        columns: ir::VectorSize::Quad,
                        rows: ir::VectorSize::Quad,
                        scalar: Scalar::F32,
                    },
                    AddressSpace::WorkGroup,
                ),
                ALL,
                COOP,
            ),
            Ee::Type(naga::proc::ResolveError::InvalidPointer(_))
        ));

        // Non-global-rooted `ptr<workgroup, array<f32, 64>>` (`assignable_global() == None`) rejected.
        let mut ng = load_ir(TypeInner::Scalar(Scalar::F32), AddressSpace::WorkGroup);
        let arr_ty = ng.global_variables.iter().next().unwrap().1.ty;
        let ptr_ty = add_ty(
            &mut ng,
            TypeInner::Pointer {
                base: arr_ty,
                space: AddressSpace::WorkGroup,
            },
        );
        for (_, e) in ng.entry_points[0].function.expressions.iter_mut() {
            if matches!(*e, Expression::GlobalVariable(_)) {
                *e = Expression::SubgroupOperationResult { ty: ptr_ty };
            }
        }
        assert!(matches!(
            ep_expr_err(&ng, ALL, COOP | Capabilities::SUBGROUP),
            Ee::InvalidPointerType(_)
        ));
    }

    #[test]
    fn stride_validation() {
        let caps = COOP | Capabilities::SHADER_INT16 | Capabilities::SHADER_INT64;
        let ir = |load, store| {
            make_coop_ir(
                TypeInner::Scalar(Scalar::F32),
                AddressSpace::WorkGroup,
                load,
                store,
            )
        };
        let bad_load = |m: &Module| {
            assert!(matches!(
                ep_expr_err(m, ALL, caps),
                Ee::InvalidCooperativeStride(_)
            ))
        };
        let bad_store = |m: &Module| {
            assert!(matches!(
                ep_fn_err(m, ALL, caps),
                Fe::InvalidCooperativeStride(_)
            ))
        };

        // Load allows `>= 0` integer; store requires `> 0` integer across all 6 integer widths.
        for s in [
            Scalar::I16,
            Scalar::U16,
            Scalar::I32,
            Scalar::U32,
            Scalar::I64,
            Scalar::U64,
        ] {
            let zero = Literal::zero(s).unwrap();
            let eight = Literal::new(8, s).unwrap();
            validate_ok(&ir(zero, Some(eight)), caps);
            bad_store(&ir(L8, Some(zero)));
            if let Some(neg) = Literal::minus_one(s) {
                bad_load(&ir(neg, None));
                bad_store(&ir(L8, Some(neg)));
            }
        }

        // Non-scalar (`ZeroValue(vec2<u32>)`) and dynamic `f32` scalar strides hit the integer-scalar check.
        bad_load(&coop_ep(
            TypeInner::Scalar(Scalar::F32),
            AddressSpace::WorkGroup,
            |m, f, ptr| {
                let v2 = add_ty(
                    m,
                    TypeInner::Vector {
                        size: ir::VectorSize::Bi,
                        scalar: Scalar::U32,
                    },
                );
                let bad_s = push_expr(f, Expression::ZeroValue(v2));
                emit_expr(f, coop_load(ptr, bad_s));
            },
        ));
        bad_load(&coop_ep(
            TypeInner::Scalar(Scalar::F32),
            AddressSpace::WorkGroup,
            |_m, f, ptr| {
                let dyn_f32 = emit_expr(f, Expression::Load { pointer: ptr });
                emit_expr(f, coop_load(ptr, dyn_f32));
            },
        ));

        // `ZeroValue(u32)` store stride and chained `Constant` load/store strides.
        // `GlobalCtx::get_const_val_from` only unwraps one `Constant`, so `cooperative_stride_is_valid`
        // walks chains with a `while let` loop; 5 hops exercise multiple iterations and ensure a
        // mutant dropping `expr_arena = gctx.global_expressions` cannot alias `store_s`.
        let mut m = ir(L8, Some(L8));
        let u32_ty = add_ty(&mut m, TypeInner::Scalar(Scalar::U32));
        let i32_ty = add_ty(&mut m, TypeInner::Scalar(Scalar::I32));
        let (load_s, store_s) = {
            let f = &m.entry_points[0].function;
            let ls = f
                .expressions
                .iter()
                .find_map(|(_, e)| match *e {
                    Expression::CooperativeLoad { ref data, .. } => Some(data.stride),
                    _ => None,
                })
                .unwrap();
            let ss = match *f.body.last().unwrap() {
                Statement::CooperativeStore { ref data, .. } => data.stride,
                _ => unreachable!(),
            };
            (ls, ss)
        };
        m.entry_points[0].function.expressions[store_s] = Expression::ZeroValue(u32_ty);
        bad_store(&m);

        let mut init = m
            .global_expressions
            .append(Expression::Literal(Literal::I32(-1)), Default::default());
        let mut c = None;
        for step in 0..5 {
            let h = m.constants.append(
                ir::Constant {
                    name: None,
                    ty: i32_ty,
                    init,
                },
                Default::default(),
            );
            if step < 4 {
                init = m
                    .global_expressions
                    .append(Expression::Constant(h), Default::default());
            }
            c = Some(h);
        }
        let chain = Expression::Constant(c.unwrap());
        m.entry_points[0].function.expressions[store_s] = chain.clone();
        bad_store(&m);
        m.entry_points[0].function.expressions[load_s] = chain;
        bad_load(&m);
    }

    #[test]
    fn compute_stage_restriction() {
        let coop = COOP | Capabilities::SUBGROUP;

        // Non-compute entry points calling cooperative helpers must be rejected.
        for helper in [
            "fn helper() { var m: coop_mat8x8<f32, C>; _ = m; }",
            "var<private> g: coop_mat8x8<f32, C>; fn helper() { _ = &g; }",
        ] {
            let m = parse_coop_wgsl(&format!(
                "{helper} @vertex fn vs() -> @builtin(position) vec4<f32> {{ helper(); return vec4<f32>(0.0); }}"
            ));
            assert!(matches!(
                validate_err(&m, ALL, coop),
                Ve::EntryPoint {
                    source: EntryPointError::ForbiddenStageOperations,
                    ..
                }
            ));
        }

        // Isolated raw-IR helpers with only a cooperative value/pointer arg (empty `expressions`,
        // avoiding `wgsl-in`'s synthetic `FunctionArgument` expressions), `Constant`, `ZeroValue`,
        // `SubgroupOperationResult`, or return type must each restrict `available_stages` to `COMPUTE`.
        let mut ir_mod = Module::default();
        let mat_ty = add_ty(&mut ir_mod, coop_mat8x8(Scalar::F32));
        let ptr_mat_ty = add_ty(
            &mut ir_mod,
            TypeInner::Pointer {
                base: mat_ty,
                space: AddressSpace::Private,
            },
        );
        let struct_mat_ty = add_ty(
            &mut ir_mod,
            TypeInner::Struct {
                members: vec![ir::StructMember {
                    name: Some("m".into()),
                    ty: mat_ty,
                    binding: None,
                    offset: 0,
                }],
                span: 256,
            },
        );
        let binding_array_ty = add_ty(
            &mut ir_mod,
            TypeInner::BindingArray {
                base: struct_mat_ty,
                size: ir::ArraySize::Dynamic,
            },
        );
        let g_zero = ir_mod
            .global_expressions
            .append(Expression::ZeroValue(mat_ty), Default::default());
        let const_h = ir_mod.constants.append(
            ir::Constant {
                name: None,
                ty: mat_ty,
                init: g_zero,
            },
            Default::default(),
        );
        let expr_fn = |expr| {
            let mut f = Function::default();
            push_expr(&mut f, expr);
            f
        };
        let [_, _, subgroup_ptr_h, _] = [
            Expression::ZeroValue(mat_ty),
            Expression::Constant(const_h),
            Expression::SubgroupOperationResult { ty: ptr_mat_ty },
            Expression::SubgroupOperationResult {
                ty: binding_array_ty,
            },
        ]
        .map(|e| ir_mod.functions.append(expr_fn(e), Default::default()));

        let mut ret_fn = Function {
            result: Some(ir::FunctionResult {
                ty: mat_ty,
                binding: None,
            }),
            ..Function::default()
        };
        ret_fn.body.push(
            Statement::Loop {
                body: ir::Block::new(),
                continuing: ir::Block::new(),
                break_if: None,
            },
            Default::default(),
        );
        ir_mod.functions.append(ret_fn, Default::default());

        for ty in [mat_ty, ptr_mat_ty] {
            ir_mod.functions.append(
                Function {
                    arguments: vec![ir::FunctionArgument {
                        name: None,
                        ty,
                        binding: None,
                    }],
                    ..Function::default()
                },
                Default::default(),
            );
        }

        let ir_info = validate_ok(&ir_mod, coop);
        for (h, _) in ir_mod.functions.iter() {
            assert_eq!(ir_info[h].available_stages, valid::ShaderStages::COMPUTE);
        }
        // Cooperative stage restriction intersects (`&=`) rather than widening `available_stages`.
        assert!(validate_ok(&ir_mod, COOP)[subgroup_ptr_h]
            .available_stages
            .is_empty());

        // `WorkGroupUniformLoadResult` with a cooperative matrix type is rejected in every stage.
        ir_mod.entry_points.push(compute_entry_point(expr_fn(
            Expression::WorkGroupUniformLoadResult { ty: mat_ty },
        )));
        assert!(matches!(
            ep_expr_err(&ir_mod, ALL, coop),
            Ee::InvalidWorkGroupUniformLoadResultType(_)
        ));

        // Ordinary `@vertex` entry point in a mixed module with an unused private cooperative
        // global and a `@compute` entry point must remain valid.
        validate_ok(
            &parse_coop_wgsl(
                "var<private> g: coop_mat8x8<f32, C>;
                 @vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
                 @compute @workgroup_size(32) fn cs() { _ = g; }",
            ),
            coop,
        );
    }

    #[test]
    fn wgsl_out_enables() {
        let caps = COOP | Capabilities::SHADER_FLOAT16;

        // `wgsl-out` emits `enable f16;` and `enable wgpu_cooperative_matrix;` for `f16`-only
        // cooperative matrices, and `enable wgpu_cooperative_matrix;` for inferred loads in both
        // entry points and regular functions (even when `CooperativeLoad` is inlined inside an
        // emitted expression without being emitted itself).
        let mut f16_only = Module::default();
        let mat_f16 = add_ty(&mut f16_only, coop_mat8x8(Scalar::F16));
        let mut ep_fn = Function::default();
        ep_fn.local_variables.append(
            ir::LocalVariable {
                name: Some("m".into()),
                ty: mat_f16,
                init: None,
            },
            Default::default(),
        );
        f16_only.entry_points.push(compute_entry_point(ep_fn));

        let ep = coop_ep(
            TypeInner::Scalar(Scalar::F32),
            AddressSpace::WorkGroup,
            |_m, f, ptr| {
                let stride = push_expr(f, S8);
                // Leave `load` un-emitted so `wgsl-out` inlines `coopLoadT` without setting `COOP_OPS`.
                let load = push_expr(f, coop_load(ptr, stride));
                let sum = emit_expr(
                    f,
                    Expression::Binary {
                        op: ir::BinaryOperator::Add,
                        left: load,
                        right: load,
                    },
                );
                f.named_expressions.insert(sum, "sum".into());
            },
        );
        let mut reg_fn = ep.clone();
        let moved = reg_fn.entry_points.pop().unwrap().function;
        reg_fn.functions.append(moved, Default::default());

        for (m, expect_f16) in [(f16_only, true), (ep, false), (reg_fn, false)] {
            let info = validate_ok(&m, caps);
            if expect_f16 {
                assert_eq!(
                    info.get_entry_point(0).available_stages,
                    valid::ShaderStages::COMPUTE
                );
            }
            let wgsl =
                naga::back::wgsl::write_string(&m, &info, naga::back::wgsl::WriterFlags::empty())
                    .unwrap();
            assert!(wgsl.contains("enable wgpu_cooperative_matrix;"));
            assert_eq!(wgsl.contains("enable f16;"), expect_f16);
            if !expect_f16 {
                assert!(wgsl.contains("coopLoadT"));
            }
            // Must use raw `parse_str` (not `parse_coop_wgsl`) so missing `enable` fails round-trip.
            let reparsed = naga::front::wgsl::parse_str(&wgsl).unwrap();
            validate_ok(&reparsed, caps);
        }
    }
}
