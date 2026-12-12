//! Tests for the WGSL front end.
//!
//! This file also contains some tests of the module validator. In some cases,
//! the validator and the frontend both raise an error, and it is easier to
//! have both tests in one place. In other cases, it might be more appropriate
//! for the validator tests to be in the `validation` test suite.

#![cfg(feature = "wgsl-in")]

use naga::{
    compact::KeepUnused,
    front::wgsl::{EnableExtension, ImplementedEnableExtension},
    valid::{self, Capabilities},
};

#[track_caller]
fn check(input: &str, snapshot: &str) {
    let output = match naga::front::wgsl::parse_str(input) {
        Ok(_) => panic!("expected parser error, but parsing succeeded!"),
        Err(err) => err.emit_to_string(input),
    };
    if output != snapshot {
        for diff in diff::lines(snapshot, &output) {
            match diff {
                diff::Result::Left(l) => println!("-{l}"),
                diff::Result::Both(l, _) => println!(" {l}"),
                diff::Result::Right(r) => println!("+{r}"),
            }
        }
        panic!("Error snapshot failed");
    }
}

#[track_caller]
fn check_error_matches(input: &str, expected_substring: &str) {
    let result = naga::front::wgsl::parse_str(input);
    let Err(ref err) = result else {
        panic!("expected ParseError, got {result:#?}");
    };
    let message = err.message();
    if !message.contains(expected_substring) {
        panic!("expected error containing '{expected_substring}', got '{message}'",);
    }
}

#[track_caller]
fn check_success(input: &str) {
    match naga::front::wgsl::parse_str(input) {
        Ok(_) => {}
        Err(err) => {
            panic!(
                "expected success, but parsing failed with:\n{}",
                err.emit_to_string(input)
            );
        }
    }
}

#[test]
fn very_negative_integers() {
    // wgpu#4492
    check(
        "const i32min = -0x80000000i;",
        r###"error: numeric literal not representable by target type: `0x80000000i`
  ┌─ wgsl:1:17
  │
1 │ const i32min = -0x80000000i;
  │                 ^^^^^^^^^^^ numeric literal not representable by target type

"###,
    );
}

#[test]
fn reserved_identifier_prefix() {
    check(
        "var __bad;",
        r###"error: Identifier starts with a reserved prefix: `__bad`
  ┌─ wgsl:1:5
  │
1 │ var __bad;
  │     ^^^^^ invalid identifier

"###,
    );
}

#[test]
fn function_without_identifier() {
    check(
        "fn () {}",
        r###"error: expected identifier, found "("
  ┌─ wgsl:1:4
  │
1 │ fn () {}
  │    ^ expected identifier

"###,
    );
}

#[test]
fn invalid_integer() {
    check(
        "fn foo([location(1.)] x: i32) {}",
        r###"error: expected identifier, found "["
  ┌─ wgsl:1:8
  │
1 │ fn foo([location(1.)] x: i32) {}
  │        ^ expected identifier

"###,
    );
}

#[test]
fn invalid_float() {
    check(
        "const scale: f32 = 1.1.;",
        r###"error: expected identifier, found ";"
  ┌─ wgsl:1:24
  │
1 │ const scale: f32 = 1.1.;
  │                        ^ expected identifier

"###,
    );
}

#[test]
fn invalid_texture_sample_type() {
    check(
        "var x: texture_2d<bool>;",
        r###"error: texture sample type must be one of f32, i32 or u32, but found bool
  ┌─ wgsl:1:19
  │
1 │ var x: texture_2d<bool>;
  │                   ^^^^ must be one of f32, i32 or u32

"###,
    );
}

#[test]
fn unknown_identifier() {
    check(
        r###"
              fn f(x: f32) -> f32 {
                  return x * schmoo;
              }
          "###,
        r###"error: no definition in scope for identifier: `schmoo`
  ┌─ wgsl:3:30
  │
3 │                   return x * schmoo;
  │                              ^^^^^^ unknown identifier

"###,
    );
}

#[test]
fn bad_texture() {
    check(
        r#"
            @group(0) @binding(0) var sampler1 : sampler;

            @fragment
            fn main() -> @location(0) vec4<f32> {
                let a = 3;
                return textureSample(a, sampler1, vec2<f32>(0.0));
            }
        "#,
        r#"error: expected an image, but found `a` which is not an image
  ┌─ wgsl:7:38
  │
7 │                 return textureSample(a, sampler1, vec2<f32>(0.0));
  │                                      ^ not an image

"#,
    );
}

#[test]
fn bad_type_cast() {
    check(
        r#"
            fn x() -> i32 {
                return i32(vec2<f32>(0.0));
            }
        "#,
        r#"error: cannot cast a vec2<f32> to a i32
  ┌─ wgsl:3:28
  │
3 │                 return i32(vec2<f32>(0.0));
  │                            ^^^^^^^^^^^^^^ cannot cast a vec2<f32> to a i32

"#,
    );
}

#[test]
fn bitcast_overloads() {
    let bitcast = |source: &str, dest: &str| {
        format!("enable f16; fn f(x: {source}) -> {dest} {{ return bitcast<{dest}>(x); }}")
    };

    for (source, dest) in [
        ("i32", "u32"),
        ("u32", "f32"),
        ("vec3<f32>", "vec3<i32>"),
        ("f16", "f16"),
        ("vec2<f16>", "vec2<f16>"),
        ("vec2<f16>", "i32"),
        ("vec2<f16>", "u32"),
        ("vec2<f16>", "f32"),
        ("vec4<f16>", "vec2<i32>"),
        ("vec4<f16>", "vec2<u32>"),
        ("vec4<f16>", "vec2<f32>"),
        ("vec2<i32>", "vec4<f16>"),
        ("vec2<u32>", "vec4<f16>"),
        ("vec2<f32>", "vec4<f16>"),
        ("i32", "vec2<f16>"),
        ("u32", "vec2<f16>"),
        ("f32", "vec2<f16>"),
    ] {
        check_success(&bitcast(source, dest));
    }

    for (source, dest) in [
        ("bool", "u32"),
        ("u32", "bool"),
        ("f16", "u32"),
        ("u32", "f16"),
        ("vec3<f16>", "vec3<u32>"),
        ("vec2<f16>", "vec2<u32>"),
        ("vec2<f16>", "vec4<f16>"),
        ("vec4<f16>", "u32"),
        ("vec2<u32>", "vec3<u32>"),
        ("vec3<u32>", "vec4<f16>"),
        ("f32", "vec2<f32>"),
        ("array<u32, 2>", "u32"),
        ("u32", "array<u32, 1>"),
    ] {
        check_error_matches(&bitcast(source, dest), "cannot cast");
    }
}

#[test]
fn bitcast_int16() {
    let bitcast = |source: &str, dest: &str| {
        format!(
            "enable f16; enable wgpu_int16; \
             fn f(x: {source}) -> {dest} {{ return bitcast<{dest}>(x); }}"
        )
    };

    for (source, dest) in [
        ("f16", "i16"),
        ("f16", "u16"),
        ("i16", "f16"),
        ("u16", "f16"),
        ("i16", "u16"),
        ("vec2<f16>", "vec2<i16>"),
        ("vec3<f16>", "vec3<u16>"),
        ("vec4<i16>", "vec4<f16>"),
        ("vec4<u16>", "vec4<f16>"),
    ] {
        no_validation_error(
            &bitcast(source, dest),
            Capabilities::SHADER_FLOAT16 | Capabilities::SHADER_INT16,
        );
    }

    for (source, dest) in [
        ("f16", "i32"),
        ("i16", "f32"),
        ("i16", "bool"),
        ("vec2<f16>", "i16"),
        ("vec2<i16>", "vec3<f16>"),
        ("vec2<i16>", "vec4<f16>"),
    ] {
        check_error_matches(&bitcast(source, dest), "cannot cast");
    }
}

#[test]
fn bitcast_abstract_operand() {
    for (value, dest) in [
        ("4294967295", "u32"),
        ("4294967295", "vec2<u32>"),
        ("1", "i32"),
        ("1", "f32"),
        ("1.0", "f32"),
        ("1.0", "i32"),
        ("1.0", "u32"),
    ] {
        let dest_value = if dest.starts_with("vec") {
            format!("{dest}({value})")
        } else {
            value.to_string()
        };
        check_success(&format!(
            "fn f() -> {dest} {{ return bitcast<{dest}>({dest_value}); }}"
        ));
    }

    check_success("enable f16; fn f() -> vec2<f16> { return bitcast<vec2<f16>>(1); }");
    check_success("enable f16; fn f() -> vec2<f16> { return bitcast<vec2<f16>>(1.0); }");
    check_success("enable f16; fn f() -> f16 { return bitcast<f16>(1.0); }");
    check_success("enable f16; fn f() -> f16 { return bitcast<f16>(1); }");
    check_success("fn f() -> vec2<u32> { return bitcast<vec2<u32>>(vec2(4294967295, 1)); }");
    check_success("fn f() -> vec2<f32> { return bitcast<vec2<f32>>(vec2(1, 2)); }");
    check_success("fn f() -> vec2<i32> { return bitcast<vec2<i32>>(vec2(1.0, 2.0)); }");
    check_success("enable f16; fn f() -> vec2<f16> { return bitcast<vec2<f16>>(vec2(1, 2)); }");
    check_success("enable f16; fn f() -> vec2<f16> { return bitcast<vec2<f16>>(vec2(1.0, 2.0)); }");
    check_success("enable f16; fn f() -> vec4<f16> { return bitcast<vec4<f16>>(vec2(1, 2)); }");
    check_error_matches(
        "fn f() -> u32 { return bitcast<u32>(4294967296); }",
        "cannot",
    );
}

#[test]
fn cross_vec2() {
    check(
        r#"
            fn x() -> f32 {
                return cross(vec2(0., 1.), vec2(0., 1.));
            }
        "#,
        "\
error: wrong type passed as argument #1 to `cross`
  ┌─ wgsl:3:24
  │
3 │                 return cross(vec2(0., 1.), vec2(0., 1.));
  │                        ^^^^^ ^^^^^^^^^^^^ argument #1 has type `vec2<{AbstractFloat}>`
  │
  = note: `cross` accepts the following types for argument #1:
  = note: allowed type: vec3<{AbstractFloat}>
  = note: allowed type: vec3<f32>
  = note: allowed type: vec3<f16>
  = note: allowed type: vec3<f64>

",
    );
}

#[test]
fn sign_unsigned() {
    check(
        r#"
            @compute @workgroup_size(1)
            fn main() {
                var input = vec4<u32>(1u);
                let value = sign(input);
            }
        "#,
        "\
error: wrong type passed as argument #1 to `sign`
  ┌─ wgsl:5:29
  │
5 │                 let value = sign(input);
  │                             ^^^^
  │
  = note: `sign` accepts the following types for argument #1:
  = note: allowed type: {AbstractInt}
  = note: allowed type: {AbstractFloat}
  = note: allowed type: i32
  = note: allowed type: i16
  = note: allowed type: i64
  = note: allowed type: f32
  = note: allowed type: f16
  = note: allowed type: f64
  = note: allowed type: vec2<{AbstractInt}>
  = note: allowed type: vec2<{AbstractFloat}>
  = note: allowed type: vec2<i32>
  = note: allowed type: vec2<i16>
  = note: allowed type: vec2<i64>
  = note: allowed type: vec2<f32>
  = note: allowed type: vec2<f16>
  = note: allowed type: vec2<f64>
  = note: allowed type: vec3<{AbstractInt}>
  = note: allowed type: vec3<{AbstractFloat}>
  = note: allowed type: vec3<i32>
  = note: allowed type: vec3<i16>
  = note: allowed type: vec3<i64>
  = note: allowed type: vec3<f32>
  = note: allowed type: vec3<f16>
  = note: allowed type: vec3<f64>
  = note: allowed type: vec4<{AbstractInt}>
  = note: allowed type: vec4<{AbstractFloat}>
  = note: allowed type: vec4<i32>
  = note: allowed type: vec4<i16>
  = note: allowed type: vec4<i64>
  = note: allowed type: vec4<f32>
  = note: allowed type: vec4<f16>
  = note: allowed type: vec4<f64>

",
    );
}

#[test]
fn cross_vec4() {
    check(
        r#"
            fn x() -> f32 {
                return cross(vec4(0., 1., 2., 3.), vec4(0., 1., 2., 3.));
            }
        "#,
        "\
error: wrong type passed as argument #1 to `cross`
  ┌─ wgsl:3:24
  │
3 │                 return cross(vec4(0., 1., 2., 3.), vec4(0., 1., 2., 3.));
  │                        ^^^^^ ^^^^^^^^^^^^^^^^^^^^ argument #1 has type `vec4<{AbstractFloat}>`
  │
  = note: `cross` accepts the following types for argument #1:
  = note: allowed type: vec3<{AbstractFloat}>
  = note: allowed type: vec3<f32>
  = note: allowed type: vec3<f16>
  = note: allowed type: vec3<f64>

",
    );
}

#[test]
fn type_not_constructible() {
    check(
        r#"
            fn x() {
                _ = atomic<i32>(0);
            }
        "#,
        r#"error: type `atomic<i32>` is not constructible
  ┌─ wgsl:3:21
  │
3 │                 _ = atomic<i32>(0);
  │                     ^^^^^^^^^^^ type is not constructible

"#,
    );
}

#[test]
fn type_not_inferable() {
    check(
        r#"
            fn x() {
                _ = mat2x2();
            }
        "#,
        r#"error: type can't be inferred
  ┌─ wgsl:3:21
  │
3 │                 _ = mat2x2();
  │                     ^^^^^^ type can't be inferred

"#,
    );
}

#[test]
fn unexpected_constructor_parameters() {
    check(
        r#"
            fn x() {
                _ = i32(0, 1);
            }
        "#,
        r#"error: unexpected components
  ┌─ wgsl:3:28
  │
3 │                 _ = i32(0, 1);
  │                            ^ unexpected components

"#,
    );
}

#[test]
fn constructor_parameter_type_mismatch() {
    check(
        r#"
            fn x() {
                _ = mat2x2<f32>(array(0, 1), vec2(2, 3));
            }
        "#,
        "error: automatic conversions cannot convert `array<{AbstractInt}, 2>` to `vec2<f32>`
  ┌─ wgsl:3:21
  │
3 │                 _ = mat2x2<f32>(array(0, 1), vec2(2, 3));
  │                     ^^^^^^^^^^^ ^^^^^^^^^^^ this expression has type array<{AbstractInt}, 2>
  │                     │\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20
  │                     a value of type vec2<f32> is required here

",
    );
}

#[test]
fn vector_constructor_incorrect_component_count() {
    // Too few components
    check(
        r#"
            fn x() {
                _ = vec4(1, 2, 3);
            }
        "#,
        r#"error: Constructor expects 4 components, found 3
  ┌─ wgsl:3:21
  │
3 │                 _ = vec4(1, 2, 3);
  │                     ^^^^^^^^^^^^^ see msg

"#,
    );

    // Too many components
    check(
        r#"
            fn x() {
                _ = vec4(1, 2, 3, 4, 5);
            }
        "#,
        r#"error: Constructor expects 4 components, found 5
  ┌─ wgsl:3:21
  │
3 │                 _ = vec4(1, 2, 3, 4, 5);
  │                     ^^^^^^^^^^^^^^^^^^^ see msg

"#,
    );

    // The outer constructor has the correct number of components, but only
    // because the inner constructor has too many.
    check(
        r#"
            fn x() {
                _ = vec4(1, vec2(2, 3, 4));
            }
        "#,
        r#"error: Constructor expects 2 components, found 3
  ┌─ wgsl:3:29
  │
3 │                 _ = vec4(1, vec2(2, 3, 4));
  │                             ^^^^^^^^^^^^^ see msg

"#,
    );
}

#[test]
fn vector_constructor_type_mismatch() {
    check(
        r#"
            fn x(a: u32) -> vec2f {
                return vec2f(a);
            }
        "#,
        r#"error: wrong type passed as argument #1 to `vec2<f32>`
  ┌─ wgsl:3:24
  │
3 │                 return vec2f(a);
  │                        ^^^^^ ^ argument #1 has type `u32`
  │
  = note: `vec2<f32>` accepts the following types for argument #1:
  = note: allowed type: f32

"#,
    );
}

#[test]
fn bad_texture_sample_type() {
    check(
        r#"
            @group(0) @binding(0) var sampler1 : sampler;
            @group(0) @binding(1) var texture : texture_2d<bool>;

            @fragment
            fn main() -> @location(0) vec4<f32> {
                return textureSample(texture, sampler1, vec2<f32>(0.0));
            }
        "#,
        r#"error: texture sample type must be one of f32, i32 or u32, but found bool
  ┌─ wgsl:3:60
  │
3 │             @group(0) @binding(1) var texture : texture_2d<bool>;
  │                                                            ^^^^ must be one of f32, i32 or u32

"#,
    );
}

#[test]
fn bad_for_initializer() {
    check(
        r#"
            fn x() {
                for ({};;) {}
            }
        "#,
        r#"error: expected for loop initializer statement (`var`/`let`/`const` declaration, assignment, `i++`/`i--` statement, function call), found "{"
  ┌─ wgsl:3:22
  │
3 │                 for ({};;) {}
  │                      ^ expected for loop initializer statement (`var`/`let`/`const` declaration, assignment, `i++`/`i--` statement, function call)

"#,
    );
}

#[test]
fn unknown_storage_class() {
    check(
        r#"
            @group(0) @binding(0) var<bad> texture: texture_2d<f32>;
        "#,
        r#"error: unknown address space: `bad`
  ┌─ wgsl:2:39
  │
2 │             @group(0) @binding(0) var<bad> texture: texture_2d<f32>;
  │                                       ^^^ unknown address space

"#,
    );
}

#[test]
fn unknown_attribute() {
    check(
        r#"
            @a
            fn x() {}
        "#,
        r#"error: unknown attribute: `a`
  ┌─ wgsl:2:14
  │
2 │             @a
  │              ^ unknown attribute

"#,
    );
}

#[test]
fn unknown_built_in() {
    check(
        r#"
            fn x(@builtin(unknown_built_in) y: u32) {}
        "#,
        r#"error: unknown builtin: `unknown_built_in`
  ┌─ wgsl:2:27
  │
2 │             fn x(@builtin(unknown_built_in) y: u32) {}
  │                           ^^^^^^^^^^^^^^^^ unknown builtin

"#,
    );
}

#[test]
fn unknown_access() {
    check(
        r#"
            var<storage,unknown_access> x: array<u32>;
        "#,
        r#"error: unknown access: `unknown_access`
  ┌─ wgsl:2:25
  │
2 │             var<storage,unknown_access> x: array<u32>;
  │                         ^^^^^^^^^^^^^^ unknown access

"#,
    );
}

#[test]
fn unknown_ident() {
    check(
        r#"
            fn main() {
                let a = b;
            }
        "#,
        r#"error: no definition in scope for identifier: `b`
  ┌─ wgsl:3:25
  │
3 │                 let a = b;
  │                         ^ unknown identifier

"#,
    );
}

#[test]
fn unknown_scalar_type() {
    check(
        r#"
            const a = vec2<vec2f>();
        "#,
        r#"error: unknown scalar type: `vec2f`
  ┌─ wgsl:2:28
  │
2 │             const a = vec2<vec2f>();
  │                            ^^^^^ unknown scalar type
  │
  = note: Valid scalar types are f32, f64, i32, u32, bool

"#,
    );
}

#[test]
fn unknown_type() {
    check(
        r#"
            const a: Vec = 10;
        "#,
        r#"error: no definition in scope for identifier: `Vec`
  ┌─ wgsl:2:22
  │
2 │             const a: Vec = 10;
  │                      ^^^ unknown identifier

"#,
    );
}

#[test]
fn unknown_storage_format() {
    check(
        r#"
            var storage1: texture_storage_1d<rgba>;
        "#,
        r#"error: unknown storage format: `rgba`
  ┌─ wgsl:2:46
  │
2 │             var storage1: texture_storage_1d<rgba>;
  │                                              ^^^^ unknown storage format

"#,
    );
}

#[test]
fn unknown_conservative_depth() {
    check(
        r#"
            @early_depth_test(abc) fn main() {}
        "#,
        r#"error: unknown conservative depth: `abc`
  ┌─ wgsl:2:31
  │
2 │             @early_depth_test(abc) fn main() {}
  │                               ^^^ unknown conservative depth

"#,
    );
}

#[test]
fn struct_member_size_too_low() {
    check(
        r#"
            struct Bar {
                @size(0) data: array<f32, 1>
            }
        "#,
        r#"error: struct member size must be at least 4
  ┌─ wgsl:3:23
  │
3 │                 @size(0) data: array<f32, 1>
  │                       ^ must be at least 4

"#,
    );
}

#[test]
fn struct_member_align_too_low() {
    check(
        r#"
            struct Bar {
                @align(8) data: vec3<f32>
            }
        "#,
        r#"error: struct member alignment must be at least 16
  ┌─ wgsl:3:24
  │
3 │                 @align(8) data: vec3<f32>
  │                        ^ must be at least 16

"#,
    );
}

#[test]
fn struct_member_non_po2_align() {
    check(
        r#"
            struct Bar {
                @align(7) data: array<f32>
            }
        "#,
        r#"error: struct member alignment must be a power of 2
  ┌─ wgsl:3:24
  │
3 │                 @align(7) data: array<f32>
  │                        ^ must be a power of 2

"#,
    );
}

#[test]
fn inconsistent_binding() {
    check(
        r#"
        fn foo(@builtin(vertex_index) @location(0) x: u32) {}
        "#,
        r#"error: input/output binding is not consistent
  ┌─ wgsl:2:16
  │
2 │         fn foo(@builtin(vertex_index) @location(0) x: u32) {}
  │                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ input/output binding is not consistent

"#,
    );
}

#[test]
fn unknown_local_function() {
    check(
        r#"
            fn x() {
                for (a();;) {}
            }
        "#,
        r#"error: no definition in scope for identifier: `a`
  ┌─ wgsl:3:22
  │
3 │                 for (a();;) {}
  │                      ^ unknown identifier

"#,
    );
}

#[test]
fn let_type_mismatch() {
    check(
        r#"
            const x: i32 = 1.0;
        "#,
        r#"error: the type of `x` is expected to be `i32`, but got `{AbstractFloat}`
  ┌─ wgsl:2:19
  │
2 │             const x: i32 = 1.0;
  │                   ^ definition of `x`

"#,
    );

    check(
        r#"
            fn foo() {
                let x: f32 = true;
            }
        "#,
        r#"error: the type of `x` is expected to be `f32`, but got `bool`
  ┌─ wgsl:3:21
  │
3 │                 let x: f32 = true;
  │                     ^ definition of `x`

"#,
    );
}

#[test]
fn var_type_mismatch() {
    check(
        r#"
            fn foo() {
                var x: f32 = 1u;
            }
        "#,
        r#"error: the type of `x` is expected to be `f32`, but got `u32`
  ┌─ wgsl:3:21
  │
3 │                 var x: f32 = 1u;
  │                     ^ definition of `x`

"#,
    );
}

#[test]
fn local_var_missing_type() {
    check(
        r#"
            fn foo() {
                var x;
            }
        "#,
        r#"error: declaration of `x` needs a type specifier or initializer
  ┌─ wgsl:3:21
  │
3 │                 var x;
  │                     ^ needs a type specifier or initializer

"#,
    );
}

#[test]
fn reserved_keyword() {
    // global var
    check(
        r#"
            var case: bool = true;
        "#,
        r###"error: name `case` is a reserved keyword
  ┌─ wgsl:2:17
  │
2 │             var case: bool = true;
  │                 ^^^^ definition of `case`

"###,
    );

    // global constant
    check(
        r#"
            const break: bool = true;
            fn foo() {
                var foo = break;
            }
        "#,
        r###"error: name `break` is a reserved keyword
  ┌─ wgsl:2:19
  │
2 │             const break: bool = true;
  │                   ^^^^^ definition of `break`

"###,
    );

    // local let
    check(
        r#"
            fn foo() {
                let enable: f32 = 1.0;
            }
        "#,
        r###"error: name `enable` is a reserved keyword
  ┌─ wgsl:3:21
  │
3 │                 let enable: f32 = 1.0;
  │                     ^^^^^^ definition of `enable`

"###,
    );

    // local var
    check(
        r#"
            fn foo() {
                var default: f32 = 1.0;
            }
        "#,
        r###"error: name `default` is a reserved keyword
  ┌─ wgsl:3:21
  │
3 │                 var default: f32 = 1.0;
  │                     ^^^^^^^ definition of `default`

"###,
    );

    // fn name
    check(
        r#"
            fn break() {}
        "#,
        r###"error: name `break` is a reserved keyword
  ┌─ wgsl:2:16
  │
2 │             fn break() {}
  │                ^^^^^ definition of `break`

"###,
    );

    // struct
    check(
        r#"
            struct override {}
        "#,
        r###"error: name `override` is a reserved keyword
  ┌─ wgsl:2:20
  │
2 │             struct override {}
  │                    ^^^^^^^^ definition of `override`

"###,
    );

    // struct member
    check(
        r#"
            struct Foo { switch: f32 }
        "#,
        r###"error: name `switch` is a reserved keyword
  ┌─ wgsl:2:26
  │
2 │             struct Foo { switch: f32 }
  │                          ^^^^^^ definition of `switch`

"###,
    );
}

#[test]
fn module_scope_identifier_redefinition() {
    // const
    check(
        r#"
            const foo: bool = true;
            const foo: bool = true;
        "#,
        r###"error: redefinition of `foo`
  ┌─ wgsl:2:19
  │
2 │             const foo: bool = true;
  │                   ^^^ previous definition of `foo`
3 │             const foo: bool = true;
  │                   ^^^ redefinition of `foo`

"###,
    );
    // var
    check(
        r#"
            var foo: bool = true;
            var foo: bool = true;
        "#,
        r###"error: redefinition of `foo`
  ┌─ wgsl:2:17
  │
2 │             var foo: bool = true;
  │                 ^^^ previous definition of `foo`
3 │             var foo: bool = true;
  │                 ^^^ redefinition of `foo`

"###,
    );

    // let and var
    check(
        r#"
            var foo: bool = true;
            const foo: bool = true;
        "#,
        r###"error: redefinition of `foo`
  ┌─ wgsl:2:17
  │
2 │             var foo: bool = true;
  │                 ^^^ previous definition of `foo`
3 │             const foo: bool = true;
  │                   ^^^ redefinition of `foo`

"###,
    );

    // function
    check(
        r#"fn foo() {}
                fn bar() {}
                fn foo() {}"#,
        r###"error: redefinition of `foo`
  ┌─ wgsl:1:4
  │
1 │ fn foo() {}
  │    ^^^ previous definition of `foo`
2 │                 fn bar() {}
3 │                 fn foo() {}
  │                    ^^^ redefinition of `foo`

"###,
    );

    // let and function
    check(
        r#"
            const foo: bool = true;
            fn foo() {}
        "#,
        r###"error: redefinition of `foo`
  ┌─ wgsl:2:19
  │
2 │             const foo: bool = true;
  │                   ^^^ previous definition of `foo`
3 │             fn foo() {}
  │                ^^^ redefinition of `foo`

"###,
    );
}

#[test]
fn matrix_with_bad_type() {
    check(
        r#"
            fn main() {
                let m = mat2x2<i32>();
            }
        "#,
        r#"error: matrix scalar type must be floating-point, but found `i32`
  ┌─ wgsl:3:32
  │
3 │                 let m = mat2x2<i32>();
  │                                ^^^ must be floating-point (e.g. `f32`)

"#,
    );

    check(
        r#"
            fn main() {
                var m: mat3x3<i32>;
            }
        "#,
        r#"error: matrix scalar type must be floating-point, but found `i32`
  ┌─ wgsl:3:31
  │
3 │                 var m: mat3x3<i32>;
  │                               ^^^ must be floating-point (e.g. `f32`)

"#,
    );
}

#[test]
fn matrix_constructor_inferred() {
    check(
        r#"
            enable wgpu_f64;
            const m: mat2x2<f64> = mat2x2<f32>(vec2(0), vec2(1));
        "#,
        r#"error: the type of `m` is expected to be `mat2x2<f64>`, but got `mat2x2<f32>`
  ┌─ wgsl:3:19
  │
3 │             const m: mat2x2<f64> = mat2x2<f32>(vec2(0), vec2(1));
  │                   ^ definition of `m`

"#,
    );
}

#[test]
fn log_f64() {
    check(
        r#"
            enable wgpu_f64;
            fn f(x: f64) -> f64 {
                return log(x);
            }
        "#,
        r#"error: wrong type passed as argument #1 to `log`
  ┌─ wgsl:3:18
  │
3 │             fn f(x: f64) -> f64 {
  │                  ^ argument #1 has type `f64`
4 │                 return log(x);
  │                        ^^^
  │
  = note: `log` accepts the following types for argument #1:
  = note: allowed type: {AbstractFloat}
  = note: allowed type: f32
  = note: allowed type: f16
  = note: allowed type: vec2<{AbstractFloat}>
  = note: allowed type: vec2<f32>
  = note: allowed type: vec2<f16>
  = note: allowed type: vec3<{AbstractFloat}>
  = note: allowed type: vec3<f32>
  = note: allowed type: vec3<f16>
  = note: allowed type: vec4<{AbstractFloat}>
  = note: allowed type: vec4<f32>
  = note: allowed type: vec4<f16>

"#,
    );
}

#[test]
fn recursion_depth_expression() {
    check(
        include_str!("deep-expression.wgsl"),
        r#"error: internal WGSL front end error
 = note: Parser recursion limit exceeded

"#,
    );
}

#[test]
fn recursion_depth_template() {
    // In debug builds on Windows, the parser overflows the default 2 MB stack of a test
    // thread before it reaches the recursion limit. Use a thread with a larger stack, as
    // `too_many_unclosed_loops` does.
    std::thread::Builder::new()
        .stack_size(1024 * 1024 * 4 /* MB */)
        .spawn(|| {
            check(
                include_str!("deep-template.wgsl"),
                r#"error: internal WGSL front end error
 = note: Parser recursion limit exceeded

"#,
            )
        })
        .unwrap()
        .join()
        .unwrap()
}

/// Check the result of validating a WGSL program against a pattern.
///
/// Unless you are generating code programmatically, the
/// `check_validation` macro will probably be more convenient to
/// use.
macro_rules! check_one_validation {
    ( $source:expr, $pattern:pat $( if $guard:expr )? ) => {
        let source = $source;
        let error = validation_error($source, naga::valid::Capabilities::default());
        #[allow(clippy::redundant_pattern_matching)]
        if ! matches!(&error, $pattern $( if $guard )? ) {
            eprintln!("validation error does not match pattern:\n\
                       source code: {}\n\
                       \n\
                       actual result:\n\
                       {:#?}\n\
                       \n\
                       expected match for pattern:\n\
                       {}",
                      &source,
                      error,
                      stringify!($pattern));
            $( eprintln!("if {}", stringify!($guard)); )?
            panic!("validation error does not match pattern");
        }
    };
    ( $source:expr, $pattern:pat $( if $guard:expr )?, $capabilities:expr ) => {
        let source = $source;
        let error = validation_error($source, $capabilities);
        #[allow(clippy::redundant_pattern_matching)]
        if ! matches!(&error, $pattern $( if $guard )? ) {
            eprintln!("validation error does not match pattern:\n\
                       source code: {}\n\
                       \n\
                       actual result:\n\
                       {:#?}\n\
                       \n\
                       expected match for pattern:\n\
                       {}",
                      &source,
                      error,
                      stringify!($pattern));
            $( eprintln!("if {}", stringify!($guard)); )?
            panic!("validation error does not match pattern");
        }
    }
}

/// Test validation of required extensions and capabilities.
///
/// This tests that the shader is rejected either if the required extension is
/// not declared in an `enable` directive, or if the validator is configured
/// without the required capability.
///
/// For the first case, we use the supplied test case source verbatim (which
/// should not include the `enable` directive), and check for a parse error
/// matching the expected error message text. For the second case, we add the
/// `enable` directive to the supplied test case, and check for a validation
/// error matching the expected pattern.
///
/// The WGSL frontend is not the only way of producing Naga IR, and the
/// validator must reject an invalid module however produced. So it is important
/// that the validator check for missing capabilities. Checking missing
/// extensions in the frontend as well can produce better error messages or
/// simplify implementation of the frontend by eliminating some cases of invalid
/// programs earlier.
///
/// Multiple capabilities can be specified in the macro argument in the case
/// where any one of them grants access to a feature (e.g. `SUBGROUP` and
/// `SUBGROUP_BARRIER` for `subgroupBarrier`). When passing multiple capabilities,
/// all of the passed capabilities must be covered by the same enable-extension.
///
/// NOTE: The only reason we don't use a function for this is because we need to syntactically
/// re-use `$val_err_pat`.
///
/// The optional $other_caps argument at the end specifies capabilities that
/// allow, the shader or would change the error message if enabled, but do not
/// get enabled by the specified enable extension. This is only currently the
/// case for `acceleration_structures` which are enabled by both ray queries
/// and ray tracing pipelines.
macro_rules! check_extension_validation {
    ( $caps:expr, $source:expr, $parse_err:expr, $val_err_pat:pat $(, $other_caps:expr)? ) => {
        #[allow(unused_mut, unused_assignments)]
        let mut other_caps = naga::valid::Capabilities::empty();
        $(other_caps = $other_caps;)?
        let caps = $caps;
        let source = $source;
        let mut ext = None;
        for cap in caps.iter() {
            match cap.extension() {
                Some(this_ext) if ext.is_none() => ext = Some(this_ext),
                Some(this_ext) if ext.is_some_and(|ext| ext != this_ext) => {
                    panic!(
                        concat!(
                            "the capabilities {:?} in `check_extension_validation` ",
                            "are not all covered by the same extension ",
                            "(found both {:?} and {:?})",
                        ),
                        caps, ext, this_ext,
                    );
                }
                _ => {}
            }
        }
        let Some(ext) = ext else {
            panic!(
                concat!(
                    "None of the capabilities {:?} in `check_extension_validation` ",
                    "are associated with an extension. ",
                    "Use `check_validation!` to check validator behavior ",
                    "when there isn't a corresponding parse error.",
                ),
                caps
            );
        };
        let directive = format!(
            "enable {};",
            naga::front::wgsl::EnableExtension::Implemented(ext).to_ident()
        );
        assert!(
            !source.contains(&directive),
            "test case for `check_extension_validation!` should not contain the enable directive",
        );

        // First check, for the expected WGSL parse error when extension is not enabled
        check(&source, $parse_err);
        let source_with_enable = format!("{directive}\n{source}");
        let module = match naga::front::wgsl::parse_str(&source_with_enable) {
            Ok(module) => module,
            Err(err) => {
                eprintln!("WGSL parse failed:");
                panic!("{}", err.emit_to_string(source));
            }
        };

        // Second check, for the expected validation error when the capability is not present
        // Don't check with explicitly allowed caps, as certain things (currently just
        // `acceleration_structure`s) can be enabled by multiple extensions
        let error = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), !(caps | other_caps))
            .validate(&module).map_err(|e|e.into_inner());
        let error = error.as_ref(); // TODO(https://github.com/gfx-rs/wgpu/issues/8153): Add tests for spans
        #[allow(clippy::redundant_pattern_matching)]
        if !matches!(error, $val_err_pat) {
            eprintln!(
                concat!(
                    "validation error without {:?} does not match pattern:\n",
                    "source code: {}\n",
                    "\n",
                    "actual result:\n",
                    "{:#?}\n",
                    "\n",
                    "expected match for pattern:\n",
                    "{}",
                ),
                caps,
                &source,
                error,
                stringify!($val_err_pat)
            );
            panic!("validation error does not match pattern");
        }

        // Also check that when multiple capabililiites can enable a feature,
        // any one of them is sufficient.
        if !caps.bits().is_power_of_two() {
            for cap in caps.iter() {
                let res = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), cap)
                    .validate(&module);

                match res {
                    Ok(_) => {}
                    Err(err) => panic!("Module did not validate with only {cap:?}: {err:?}"),
                }
            }
        }
    };
}

macro_rules! check_validation {
    // We want to support an optional guard expression after the pattern, so
    // that we can check values we can't match against, like strings.
    // Unfortunately, we can't simply include `$( if $guard:expr )?` in the
    // pattern, because Rust treats `?` as a repetition operator, and its count
    // (0 or 1) will not necessarily match `$source`.
    ( $( $source:literal ),* : $pattern:pat ) => {
        $(
            check_one_validation!($source, $pattern);
        )*
    };
    ( $( $source:literal ),* : $pattern:pat, $capabilities:expr ) => {
        $(
            check_one_validation!($source, $pattern, $capabilities);
        )*
    };
    ( $( $source:literal ),* : $pattern:pat if $guard:expr ) => {
        $(
            check_one_validation!($source, $pattern if $guard);
        )*
    };
    ( $( $source:literal ),* : $pattern:pat if $guard:expr, $capabilities:expr ) => {
        $(
            check_one_validation!($source, $pattern if $guard, $capabilities);
        )*
    }
}

#[cfg_attr(
    not(target_pointer_width = "32"),
    expect(
        clippy::result_large_err,
        reason = "`ValidationError` is large enough that it should usually be boxed, \
              but this is only a test, and it makes the `match` expressions \
              in the callers a bit cleaner. \
              This lint does not trigger on 32-bit builds."
    )
)]
#[track_caller]
fn validation_error(
    source: &str,
    caps: naga::valid::Capabilities,
) -> Result<naga::valid::ModuleInfo, naga::valid::ValidationError> {
    let module = match naga::front::wgsl::parse_str(source) {
        Ok(module) => module,
        Err(err) => {
            eprintln!("WGSL parse failed:");
            panic!("{}", err.emit_to_string(source));
        }
    };
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
        .validate(&module)
        .map_err(|e| e.into_inner()) // TODO(https://github.com/gfx-rs/wgpu/issues/8153): Add tests for spans
}

/// Check that a shader validates successfully.
///
/// In a few tests it is useful to check conditions where a validation error
/// should be absent alongside conditions where it should be present. This
/// wrapper is less confusing than `validation_error().unwrap()`.
#[track_caller]
fn no_validation_error(source: &str, caps: naga::valid::Capabilities) {
    validation_error(source, caps).unwrap();
}

#[test]
fn int64_capability_and_enable() {
    // A zero value expression
    check_extension_validation! {
        Capabilities::SHADER_INT64,
        r#"fn foo() {
            let a = u64();
        }
        "#,
        r#"error: the `wgpu_int64` enable extension is not enabled
  ┌─ wgsl:2:21
  │
2 │             let a = u64();
  │                     ^^^ the `wgpu_int64` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_int64;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::WidthError(naga::valid::WidthError::MissingCapability { flag: "SHADER_INT64", .. }),
            ..
        })
    }

    // Literals (via constructor)
    check_extension_validation! {
        Capabilities::SHADER_INT64,
        r#"fn foo() {
            let a = u64(1);
        }
        "#,
        r#"error: the `wgpu_int64` enable extension is not enabled
  ┌─ wgsl:2:21
  │
2 │             let a = u64(1);
  │                     ^^^ the `wgpu_int64` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_int64;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::Expression {
                source: naga::valid::ExpressionError::Literal(
                    naga::valid::LiteralError::Width(
                        naga::valid::WidthError::MissingCapability { flag: "SHADER_INT64", .. }
                    )
                ),
                ..
            },
            ..
        })
    }

    // `u64`-typed declarations
    check_extension_validation! {
        Capabilities::SHADER_INT64,
        "var input: u64;",
        r#"error: the `wgpu_int64` enable extension is not enabled
  ┌─ wgsl:1:12
  │
1 │ var input: u64;
  │            ^^^ the `wgpu_int64` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_int64;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::WidthError(naga::valid::WidthError::MissingCapability { flag: "SHADER_INT64", .. }),
            ..
        })
    }

    // `i64`-typed declarations
    check_extension_validation! {
        Capabilities::SHADER_INT64,
        "var input: i64;",
        r#"error: the `wgpu_int64` enable extension is not enabled
  ┌─ wgsl:1:12
  │
1 │ var input: i64;
  │            ^^^ the `wgpu_int64` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_int64;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::WidthError(naga::valid::WidthError::MissingCapability { flag: "SHADER_INT64", .. }),
            ..
        })
    }

    // Literals with an `li` or `lu` suffix
    check_extension_validation! {
        Capabilities::SHADER_INT64,
        r#"fn foo() {
            let a = 1lu;
        }
        "#,
        r#"error: the `wgpu_int64` enable extension is not enabled
  ┌─ wgsl:2:21
  │
2 │             let a = 1lu;
  │                     ^^^ the `wgpu_int64` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_int64;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::Expression {
                source: naga::valid::ExpressionError::Literal(
                    naga::valid::LiteralError::Width(
                        naga::valid::WidthError::MissingCapability { flag: "SHADER_INT64", .. }
                    )
                ),
                ..
            },
            ..
        })
    }
}

#[test]
fn per_vertex_capability() {
    check_validation! {
            r#"
            enable wgpu_per_vertex;

            @fragment
            fn fs_main(@location(0) @interpolate(per_vertex) v: array<f32, 3>) -> @location(0) vec4<f32> {
                return vec4(v[0], v[1], v[2], 1.0);
            }
        "#:
            Err(
        naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Fragment,
            source: valid::EntryPointError::Argument(
                0,
                valid::VaryingError::UnsupportedCapability(
                    Capabilities::PER_VERTEX,

                ),
            ),
            ..
        },
    )
        }
}

#[test]
fn linear_interpolation_capability() {
    // Regression test for https://github.com/gfx-rs/wgpu/issues/9971: `@interpolate(linear)`
    // has no GLSL ES equivalent, so it must be rejected during validation rather than
    // silently passing and then failing in the GLSL backend at pipeline creation.
    let source = r#"
        @fragment
        fn fs_main(@location(0) @interpolate(linear) v: f32) -> @location(0) vec4<f32> {
            return vec4(v, 0.0, 0.0, 1.0);
        }
    "#;

    check_one_validation! {
        source,
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Fragment,
            source: valid::EntryPointError::Argument(
                0,
                valid::VaryingError::UnsupportedCapability(Capabilities::LINEAR_INTERPOLATION),
            ),
            ..
        })
    }

    no_validation_error(
        source,
        Capabilities::default() | Capabilities::LINEAR_INTERPOLATION,
    );
}

#[test]
fn multiple_enables_valid() {
    check_success(
        r#"
            enable f16;
            enable f16;
            const a: f16 = 1.0h;
        "#,
    );
}

#[test]
fn float16_capability_and_enable() {
    // A zero value expression
    check_extension_validation! {
        Capabilities::SHADER_FLOAT16,
        r#"fn foo() {
            let a = f16();
        }
        "#,
        r#"error: the `f16` enable extension is not enabled
  ┌─ wgsl:2:21
  │
2 │             let a = f16();
  │                     ^^^ the `f16` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable f16;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::WidthError(naga::valid::WidthError::MissingCapability { flag: "FLOAT16", .. }),
            ..
        })
    }

    // Literals
    check_extension_validation! {
        Capabilities::SHADER_FLOAT16,
        r#"fn foo() {
            let a = f16(1);
        }
        "#,
        r#"error: the `f16` enable extension is not enabled
  ┌─ wgsl:2:21
  │
2 │             let a = f16(1);
  │                     ^^^ the `f16` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable f16;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::Expression {
                source: naga::valid::ExpressionError::Literal(
                    naga::valid::LiteralError::Width(
                        naga::valid::WidthError::MissingCapability { flag: "FLOAT16", .. }
                    )
                ),
                ..
            },
            ..
        })
    }
    check_extension_validation! {
        Capabilities::SHADER_FLOAT16,
        r#"
            const a = 1.0h;
        "#,
        r#"error: the `f16` enable extension is not enabled
  ┌─ wgsl:2:23
  │
2 │             const a = 1.0h;
  │                       ^^^^ the `f16` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable f16;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::WidthError(naga::valid::WidthError::MissingCapability { flag: "FLOAT16", .. }),
            ..
        })
    }

    // `f16`-typed declarations
    check_extension_validation! {
        Capabilities::SHADER_FLOAT16,
        r#"
            const a: f16 = 1.0;
        "#,
        r#"error: the `f16` enable extension is not enabled
  ┌─ wgsl:2:22
  │
2 │             const a: f16 = 1.0;
  │                      ^^^ the `f16` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable f16;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::WidthError(naga::valid::WidthError::MissingCapability { flag: "FLOAT16", .. }),
            ..
        })
    }
    check_extension_validation! {
        Capabilities::SHADER_FLOAT16,
        "var input: f16;",
        r#"error: the `f16` enable extension is not enabled
  ┌─ wgsl:1:12
  │
1 │ var input: f16;
  │            ^^^ the `f16` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable f16;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::WidthError(naga::valid::WidthError::MissingCapability { flag: "FLOAT16", .. }),
            ..
        })
    }
}

#[test]
fn int16_capability_and_enable() {
    // A zero value expression
    check_extension_validation! {
        Capabilities::SHADER_INT16,
        r#"fn foo() {
            let a = u16();
        }
        "#,
        r#"error: the `wgpu_int16` enable extension is not enabled
  ┌─ wgsl:2:21
  │
2 │             let a = u16();
  │                     ^^^ the `wgpu_int16` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_int16;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::WidthError(naga::valid::WidthError::MissingCapability { flag: "SHADER_INT16", .. }),
            ..
        })
    }

    // Literals (via constructor)
    check_extension_validation! {
        Capabilities::SHADER_INT16,
        r#"fn foo() {
            let a = u16(1);
        }
        "#,
        r#"error: the `wgpu_int16` enable extension is not enabled
  ┌─ wgsl:2:21
  │
2 │             let a = u16(1);
  │                     ^^^ the `wgpu_int16` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_int16;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::Expression {
                source: naga::valid::ExpressionError::Literal(
                    naga::valid::LiteralError::Width(
                        naga::valid::WidthError::MissingCapability { flag: "SHADER_INT16", .. }
                    )
                ),
                ..
            },
            ..
        })
    }

    // `u16`-typed declarations
    check_extension_validation! {
        Capabilities::SHADER_INT16,
        "var input: u16;",
        r#"error: the `wgpu_int16` enable extension is not enabled
  ┌─ wgsl:1:12
  │
1 │ var input: u16;
  │            ^^^ the `wgpu_int16` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_int16;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::WidthError(naga::valid::WidthError::MissingCapability { flag: "SHADER_INT16", .. }),
            ..
        })
    }

    // `i16`-typed declarations
    check_extension_validation! {
        Capabilities::SHADER_INT16,
        "var input: i16;",
        r#"error: the `wgpu_int16` enable extension is not enabled
  ┌─ wgsl:1:12
  │
1 │ var input: i16;
  │            ^^^ the `wgpu_int16` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_int16;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::WidthError(naga::valid::WidthError::MissingCapability { flag: "SHADER_INT16", .. }),
            ..
        })
    }
}

#[test]
fn int16_in_atomic() {
    check_validation! {
        "enable wgpu_int16; @group(0) @binding(0) var<storage> a: atomic<u16>;",
        "enable wgpu_int16; @group(0) @binding(0) var<storage> a: atomic<i16>;":
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::InvalidAtomicWidth(_, 2),
            ..
        }),
        naga::valid::Capabilities::SHADER_INT16
    }
}

#[test]
fn int16_subgroup_bitwise_rejected() {
    check_validation! {
        "enable wgpu_int16; @compute @workgroup_size(1) fn main() { var v = i16(1); v = subgroupAnd(v); }",
        "enable wgpu_int16; @compute @workgroup_size(1) fn main() { var v = i16(1); v = subgroupOr(v); }",
        "enable wgpu_int16; @compute @workgroup_size(1) fn main() { var v = i16(1); v = subgroupXor(v); }",
        "enable wgpu_int16; @compute @workgroup_size(1) fn main() { var v = u16(1); v = subgroupAnd(v); }":
        Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::Function(
                naga::valid::FunctionError::InvalidSubgroup(
                    naga::valid::SubgroupError::InvalidOperand(_),
                ),
            ),
            ..
        }),
        naga::valid::Capabilities::SHADER_INT16 | naga::valid::Capabilities::SUBGROUP
    }
}

#[test]
fn int16_in_immediate() {
    check_validation! {
        "enable wgpu_int16; var<immediate> input: i16;",
        "enable wgpu_int16; var<immediate> input: u16;",
        "enable wgpu_int16; var<immediate> input: vec2<i16>;",
        "enable wgpu_int16; struct S { a: u16 }; var<immediate> input: S;":
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::InvalidImmediateType(
                naga::valid::ImmediateError::InvalidScalar(_)
            ),
            ..
        }),
        naga::valid::Capabilities::SHADER_INT16 | naga::valid::Capabilities::IMMEDIATES
    }
}

#[test]
fn array_in_immediate() {
    check_validation! {
        "var<immediate> input: array<u32, 4>;",
        "var<immediate> input: array<u32>;",
        "struct S { a: array<u32, 4> }; var<immediate> input: S;":
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::InvalidImmediateType(
                naga::valid::ImmediateError::InvalidArray
            ),
            ..
        }),
        naga::valid::Capabilities::IMMEDIATES
    }
}

#[test]
fn float16_in_atomic() {
    check_validation! {
        "enable f16; var<storage> a: atomic<f16>;":
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::InvalidAtomicWidth(
                naga::ScalarKind::Float,
                2
            ),
            ..
        }),
        naga::valid::Capabilities::SHADER_FLOAT16
    }
}

#[test]
fn invalid_arrays() {
    check_validation! {
        "alias Bad = array<array<f32>, 4>;",
        "alias Bad = array<sampler, 4>;",
        "alias Bad = array<texture_2d<f32>, 4>;":
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::InvalidArrayBaseType(_),
            ..
        })
    }

    check_validation! {
        "enable wgpu_int64; var<uniform> input: array<u64, 2>;",
        "var<uniform> input: array<vec2<u32>, 2>;":
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::Alignment(naga::AddressSpace::Uniform,_,_),
            ..
        }),
        naga::valid::Capabilities::SHADER_INT64
    }

    check_validation! {
        r#"
            fn main() -> f32 {
                let a = array<f32, 3>(0., 1., 2.);
                return a[-1];
            }
        "#:
        Err(
            naga::valid::ValidationError::Function {
                name,
                source: naga::valid::FunctionError::Expression {
                    source: naga::valid::ExpressionError::NegativeIndex(_),
                    ..
                },
                ..
            }
        )
            if name == "main"
    }

    check(
        "alias Bad = array<f32, true>;",
        r###"error: must be a const-expression that resolves to a concrete integer scalar (`u32` or `i32`)
  ┌─ wgsl:1:24
  │
1 │ alias Bad = array<f32, true>;
  │                        ^^^^ must resolve to `u32` or `i32`

"###,
    );

    check(
        r#"
            const length: f32 = 2.718;
            alias Bad = array<f32, length>;
        "#,
        r###"error: must be a const-expression that resolves to a concrete integer scalar (`u32` or `i32`)
  ┌─ wgsl:3:36
  │
3 │             alias Bad = array<f32, length>;
  │                                    ^^^^^^ must resolve to `u32` or `i32`

"###,
    );

    check(
        "alias Bad = array<f32, 0>;",
        r###"error: array element count must be positive (> 0)
  ┌─ wgsl:1:24
  │
1 │ alias Bad = array<f32, 0>;
  │                        ^ must be positive

"###,
    );

    check(
        "alias Bad = array<f32, -1>;",
        r###"error: array element count must be positive (> 0)
  ┌─ wgsl:1:24
  │
1 │ alias Bad = array<f32, -1>;
  │                        ^^ must be positive

"###,
    );
}

#[test]
fn discard_in_wrong_stage() {
    check_validation! {
        "@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if global_id.x == 3u {
        discard;
    }
}":
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Compute,
            source: naga::valid::EntryPointError::ForbiddenStageOperations,
            ..
        })
    }

    check_validation! {
        "@vertex
fn main() -> @builtin(position) vec4<f32> {
    if true {
        discard;
    }
    return vec4<f32>();
}":
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Vertex,
            source: naga::valid::EntryPointError::ForbiddenStageOperations,
            ..
        })
    }
}

#[test]
fn invalid_structs() {
    check_validation! {
        "struct Bad { data: sampler }",
        "struct Bad { data: texture_2d<f32> }":
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::InvalidData(_),
            ..
        })
    }

    check_validation! {
        "struct Bad { data: array<f32>, other: f32, }":
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::InvalidDynamicArray(_, _),
            ..
        })
    }

    check_validation! {
        "struct Empty {}":
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::EmptyStruct,
            ..
        })
    }
}

#[test]
fn struct_type_mismatch_in_assignment() {
    check_validation!(
        "
        struct Foo { a: u32 };
        struct Bar { a: u32 };
        fn main() {
            var x: Bar = Bar(1);
            x = Foo(1);
        }
        ":
        Err(naga::valid::ValidationError::Function {
            handle: _,
            name: function_name,
            source: naga::valid::FunctionError::InvalidStoreTypes { .. },
        })
        // The validation error is reported at the call, i.e., in `main`
        if function_name == "main"
    );
}

#[test]
fn struct_type_mismatch_in_let_decl() {
    check(
        "
        struct Foo { a: u32 };
        struct Bar { a: u32 };
        fn main() {
            let x: Bar = Foo(1);
        }
        ",
        "error: the type of `x` is expected to be `Bar`, but got `Foo`
  ┌─ wgsl:5:17
  │
5 │             let x: Bar = Foo(1);
  │                 ^ definition of `x`

",
    );
}

#[test]
fn struct_type_mismatch_in_return_value() {
    check(
        "
        struct Foo { a: u32 };
        struct Bar { a: u32 };
        fn bar() -> Bar {
            return Foo(1);
        }
        ",
        r#"error: expected `Bar`, found `Foo`
  ┌─ wgsl:5:20
  │
5 │             return Foo(1);
  │                    ^^^^^^ this expression has type `Foo`

"#,
    );
}

#[test]
fn struct_type_mismatch_in_argument() {
    check(
        "
        struct Foo { a: u32 };
        struct Bar { a: u32 };
        fn bar(a: Bar) {}
        fn main() {
            bar(Foo(1));
        }
        ",
        r#"error: expected `Bar`, found `Foo`
  ┌─ wgsl:6:17
  │
6 │             bar(Foo(1));
  │                 ^^^^^^ this expression has type `Foo`

"#,
    );
}

/// Regression test for <https://github.com/gfx-rs/wgpu/issues/7419>: a
/// constructor component of the wrong concrete type used to be reported by the
/// IR validator as `Composing 0's component type is not expected`.
#[test]
fn type_mismatch_in_composite_constructor() {
    check(
        "
        fn main() {
            var a = array<vec2<u32>, 2>(1u, 2u);
        }
        ",
        r#"error: expected `vec2<u32>`, found `u32`
  ┌─ wgsl:3:21
  │
3 │             var a = array<vec2<u32>, 2>(1u, 2u);
  │                     ^^^^^^^^^^^^^^^^^^^ ^^ this expression has type `u32`
  │                     │                    
  │                     a value of type `vec2<u32>` is required here

"#,
    );

    check(
        "
        struct S { inner: array<u32, 4> }
        fn main() {
            var s = S(1u);
        }
        ",
        r#"error: expected `array<u32, 4>`, found `u32`
  ┌─ wgsl:2:9
  │
2 │         struct S { inner: array<u32, 4> }
  │         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ a value of type `array<u32, 4>` is required here
3 │         fn main() {
4 │             var s = S(1u);
  │                       ^^ this expression has type `u32`

"#,
    );
}

#[test]
fn struct_type_mismatch_in_global_var() {
    check(
        "
        struct Foo { a: u32 };
        struct Bar { a: u32 };

        var<uniform> foo: Foo = Bar(1);
        ",
        "error: the type of `foo` is expected to be `Foo`, but got `Bar`
  ┌─ wgsl:5:22
  │
5 │         var<uniform> foo: Foo = Bar(1);
  │                      ^^^ definition of `foo`

",
    );
}

#[test]
fn struct_type_mismatch_in_global_const() {
    check(
        "
        struct Foo { a: u32 };
        struct Bar { a: u32 };

        const foo: Foo = Bar(1);
        ",
        "error: the type of `foo` is expected to be `Foo`, but got `Bar`
  ┌─ wgsl:5:15
  │
5 │         const foo: Foo = Bar(1);
  │               ^^^ definition of `foo`

",
    );
}

#[test]
fn invalid_functions() {
    check_validation! {
        "fn unacceptable_unsized(arg: array<f32>) { }",
        "
        struct Unsized { data: array<f32> }
        fn unacceptable_unsized(arg: Unsized) { }
        ":
        Err(naga::valid::ValidationError::Function {
            name: function_name,
            source: naga::valid::FunctionError::InvalidArgumentType {
                index: 0,
                name: argument_name,
            },
            ..
        })
        if function_name == "unacceptable_unsized" && argument_name == "arg"
    }

    // Pointer's address space cannot hold unsized data.
    check_validation! {
        "fn unacceptable_unsized(arg: ptr<workgroup, array<f32>>) { }",
        "
        struct Unsized { data: array<f32> }
        fn unacceptable_unsized(arg: ptr<workgroup, Unsized>) { }
        ":
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::InvalidPointerToUnsized {
                base: _,
                space: naga::AddressSpace::WorkGroup,
            },
            ..
        })
    }

    // Pointers of these address spaces cannot be passed as arguments.
    check_validation! {
        "fn unacceptable_ptr_space(arg: ptr<storage, array<f32>>) { }":
        Err(naga::valid::ValidationError::Function {
            name: function_name,
            source: naga::valid::FunctionError::InvalidArgumentPointerSpace {
                index: 0,
                name: argument_name,
                space: naga::AddressSpace::Storage { .. },
            },
            ..
        })
        if function_name == "unacceptable_ptr_space" && argument_name == "arg"
    }
    check_validation! {
        "fn unacceptable_ptr_space(arg: ptr<uniform, f32>) { }":
        Err(naga::valid::ValidationError::Function {
            name: function_name,
            source: naga::valid::FunctionError::InvalidArgumentPointerSpace {
                index: 0,
                name: argument_name,
                space: naga::AddressSpace::Uniform,
            },
            ..
        })
        if function_name == "unacceptable_ptr_space" && argument_name == "arg"
    }
    check_validation! {
        "fn unacceptable_ptr_space(arg: ptr<workgroup, f32>) { }":
        Err(naga::valid::ValidationError::Function {
            name: function_name,
            source: naga::valid::FunctionError::InvalidArgumentPointerSpace {
                index: 0,
                name: argument_name,
                space: naga::AddressSpace::WorkGroup,
            },
            ..
        })
        if function_name == "unacceptable_ptr_space" && argument_name == "arg"
    }

    check_validation! {
        "
        struct AFloat {
          said_float: f32
        };
        @group(0) @binding(0)
        var<storage> float: AFloat;

        fn return_pointer() -> ptr<storage, f32> {
           return &float.said_float;
        }
        ":
        Err(naga::valid::ValidationError::Function {
            name: function_name,
            source: naga::valid::FunctionError::NonConstructibleReturnType,
            ..
        })
        if function_name == "return_pointer"
    }

    check_error_matches(
        "
        struct Atom {
            a: atomic<u32>
        }
        @group(0) @binding(0)
        var<storage> atom: Atom;

        fn return_atomic() -> Atom {
           return atom;
        }
        ",
        "direct access to atomic variable is not allowed",
    );
}

/// Without `unrestricted_pointer_parameters`, a pointer argument must have the
/// same memory view as its root identifier.
///
/// <https://github.com/gfx-rs/wgpu/issues/6875>
/// <https://github.com/gfx-rs/wgpu/issues/4540>
#[test]
fn derived_pointer_call_argument() {
    check_validation! {
        "
        struct S { a: f32, b: array<f32, 4> }
        fn take(p: ptr<function, f32>) {}
        fn f() { var s: S; take(&s.a); }
        ",
        "
        struct S { a: f32, b: array<f32, 4> }
        fn take(p: ptr<function, f32>) {}
        fn f() { var s: S; let i = 2; take(&s.b[i]); }
        ",
        "
        struct S { a: f32 }
        fn take(p: ptr<function, f32>) {}
        fn f(s: ptr<function, S>) { let p = &(*s).a; take(p); }
        ":
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::InvalidCall {
                error: naga::valid::CallError::DerivedPointerArgument { index: 0, .. },
                ..
            },
            ..
        })
    }

    no_validation_error(
        "
        struct S { a: f32 }
        fn take(p: ptr<function, f32>) {}
        fn take_value(x: f32) {}
        fn forward(p: ptr<function, f32>) { take(p); }
        fn f() { var x: f32; var s: S; take(&x); forward(&x); take_value(s.a); }
        ",
        naga::valid::Capabilities::default(),
    );

    no_validation_error(
        "
        struct S { a: f32, b: array<f32, 4> }
        fn take(p: ptr<function, f32>) {}
        fn f() { var s: S; let i = 2; take(&s.a); take(&s.b[i]); }
        ",
        naga::valid::Capabilities::UNRESTRICTED_POINTER_PARAMETERS,
    );
}

/// `Capabilities::UNRESTRICTED_POINTER_PARAMETERS` only allows partial memory
/// views. Pointer parameters stay limited to the `function` and `private`
/// address spaces with or without it.
#[test]
fn unrestricted_pointer_parameters_keeps_address_space_rule() {
    let workgroup_shader = "
        var<workgroup> w: f32;
        fn take(p: ptr<workgroup, f32>) -> f32 { return *p; }
        @compute @workgroup_size(1)
        fn main() { _ = take(&w); }
    ";
    for caps in [
        naga::valid::Capabilities::default(),
        naga::valid::Capabilities::UNRESTRICTED_POINTER_PARAMETERS,
    ] {
        assert!(matches!(
            validation_error(workgroup_shader, caps),
            Err(naga::valid::ValidationError::Function {
                source: naga::valid::FunctionError::InvalidArgumentPointerSpace {
                    index: 0,
                    space: naga::AddressSpace::WorkGroup,
                    ..
                },
                ..
            })
        ));
    }
}

/// Regression test for <https://github.com/gfx-rs/wgpu/issues/10046>.
///
/// Loading a value whose type contains an atomic, even nested inside a
/// struct or array, must be rejected by the front end. It used to reach the
/// backends, where the HLSL writer panicked.
#[test]
fn load_type_containing_atomic() {
    check(
        "
        struct Inner { a: atomic<u32> }
        struct Outer { inner: Inner }
        @group(0) @binding(0) var<storage, read_write> s: Outer;
        fn f() {
            let x = s;
        }
        ",
        r#"error: direct access to atomic variable is not allowed
  ┌─ wgsl:6:21
  │
6 │             let x = s;
  │                     ^ atomic variables cannot be accessed directly; use atomic built-in functions

"#,
    );

    check_error_matches(
        "
        struct S { a: atomic<u32> }
        @group(0) @binding(0) var<storage, read_write> s: S;
        fn f() {
            _ = s;
        }
        ",
        "direct access to atomic variable is not allowed",
    );

    check_error_matches(
        "
        struct S { a: array<atomic<u32>, 2> }
        @group(0) @binding(0) var<storage, read_write> s: S;
        fn f() {
            let x = s.a;
        }
        ",
        "direct access to atomic variable is not allowed",
    );

    // Accessing the atomic through the built-in functions is still fine.
    check_success(
        "
        struct Inner { a: atomic<u32> }
        struct Outer { inner: Inner, arr: array<atomic<u32>, 2> }
        @group(0) @binding(0) var<storage, read_write> s: Outer;
        fn f() -> u32 {
            atomicStore(&s.inner.a, 1u);
            atomicAdd(&s.arr[1], 1u);
            let p = &s.inner;
            return atomicLoad(&(*p).a);
        }
        ",
    );
}

#[test]
fn invalid_return_type() {
    check(
        "fn invalid_return_type() -> i32 { return 0u; }",
        r#"error: expected `i32`, found `u32`
  ┌─ wgsl:1:42
  │
1 │ fn invalid_return_type() -> i32 { return 0u; }
  │                                          ^^ this expression has type `u32`

"#,
    );
}

#[test]
fn pointer_type_equivalence() {
    check_validation! {
        r#"
            fn f(pv: ptr<function, vec2<f32>>) { }

            fn g() {
               var m: mat2x2<f32>;
               let pv: ptr<function, vec2<f32>> = &m[0];

               f(pv);
            }
        "#:
        Ok(_),
        naga::valid::Capabilities::UNRESTRICTED_POINTER_PARAMETERS
    }
}

#[test]
fn missing_bindings() {
    check_validation! {
        "
        @fragment
        fn fragment(_input: vec4<f32>) -> @location(0) vec4<f32> {
           return _input;
        }
        ":
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Fragment,
            source: naga::valid::EntryPointError::Argument(
                0,
                naga::valid::VaryingError::MissingBinding,
            ),
            ..
        })
    }

    check_validation! {
        "
        @fragment
        fn fragment(@location(0) _input: vec4<f32>, more_input: f32) -> @location(0) vec4<f32> {
           return _input + more_input;
        }
        ":
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Fragment,
            source: naga::valid::EntryPointError::Argument(
                1,
                naga::valid::VaryingError::MissingBinding,
            ),
            ..
        })
    }

    check_validation! {
        "
        @fragment
        fn fragment(@location(0) _input: vec4<f32>) -> vec4<f32> {
           return _input;
        }
        ":
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Fragment,
            source: naga::valid::EntryPointError::Result(
                naga::valid::VaryingError::MissingBinding,
            ),
            ..
        })
    }

    check_validation! {
        "
        struct FragmentIn {
          @location(0) pos: vec4<f32>,
          uv: vec2<f32>
        }

        @fragment
        fn fragment(_input: FragmentIn) -> @location(0) vec4<f32> {
           return _input.pos;
        }
        ":
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Fragment,
            source: naga::valid::EntryPointError::Argument(
                0,
                naga::valid::VaryingError::MemberMissingBinding(1),
            ),
            ..
        })
    }
}

#[test]
fn missing_bindings2() {
    check_validation! {
        "
        @vertex
        fn vertex() {}
        ":
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Vertex,
            source: naga::valid::EntryPointError::MissingVertexOutputPosition,
            ..
        })
    }

    check_validation! {
        "
        struct VertexOut {
            @location(0) a: vec4<f32>,
        }

        @vertex
        fn vertex() -> VertexOut {
            return VertexOut(vec4<f32>());
        }
        ":
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Vertex,
            source: naga::valid::EntryPointError::MissingVertexOutputPosition,
            ..
        })
    }
}

#[test]
fn invalid_blend_src() {
    use naga::valid::{TypeError, ValidationError, VaryingError};

    // Missing capability or enable directive
    check_extension_validation! {
        Capabilities::DUAL_SOURCE_BLENDING,
        "
        struct FragmentOutput {
            @location(0) @blend_src(0) output0: vec4<f32>,
            @location(0) @blend_src(1) output1: vec4<f32>,
        }
        @fragment
        fn main() -> FragmentOutput { return FragmentOutput(vec4(0.0), vec4(1.0)); }
        ",
        r###"error: the `dual_source_blending` enable extension is not enabled
  ┌─ wgsl:3:27
  │
3 │             @location(0) @blend_src(0) output0: vec4<f32>,
  │                           ^^^^^^^^^ the `dual_source_blending` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable dual_source_blending;` at the top of the shader, before any other items.

"###,
        Err(
            ValidationError::Type {
                source: TypeError::MissingCapability(Capabilities::DUAL_SOURCE_BLENDING),
                ..
            },
        )
    }

    // Using blend_src on an input.
    check_validation! {
        "
        enable dual_source_blending;
        @fragment
        fn main(@location(0) @blend_src(0) input: f32) -> vec4f { return vec4f(0.0); }
        ":
        Err(
            ValidationError::EntryPoint {
                stage: naga::ShaderStage::Fragment,
                source: naga::valid::EntryPointError::Argument(
                    0,
                    VaryingError::BlendSrcNotOnStructMember,
                ),
                ..
            },
        ),
        Capabilities::DUAL_SOURCE_BLENDING
    }

    // Using blend_src as output on something that isn't a fragment shader.
    check_validation! {
        "
        enable dual_source_blending;
        struct VertexOutput {
            @location(0) @blend_src(0) output0: vec4<f32>,
            @location(0) @blend_src(1) output1: vec4<f32>,
        }
        @vertex
        fn main() -> VertexOutput { return VertexOutput(vec4(0.0), vec4(1.0)); }
        ":
        Err(
            ValidationError::EntryPoint {
                stage: naga::ShaderStage::Vertex,
                source: naga::valid::EntryPointError::Result(
                    VaryingError::InvalidAttributeInStage("blend_src", naga::ShaderStage::Vertex),
                ),
                ..
            },
        ),
        Capabilities::DUAL_SOURCE_BLENDING
    }

    // Invalid blend_src index.
    check_validation! {
        "
        enable dual_source_blending;
        struct FragmentOutput {
            @location(0) @blend_src(0) output0: vec4<f32>,
            @location(0) @blend_src(2) output1: vec4<f32>,
        }
        @fragment
        fn main() -> FragmentOutput { return FragmentOutput(vec4(0.0), vec4(1.0)); }
        ":
        Err(
            ValidationError::Type {
                source: TypeError::InvalidBlendSrc(
                    VaryingError::InvalidBlendSrcIndex {
                        location: 0,
                        blend_src: 2,
                    }
                ),
                ..
            },
        ),
        Capabilities::DUAL_SOURCE_BLENDING
    }

    // Using a location other than 0 on blend_src
    check_validation! {
        "
        enable dual_source_blending;
        struct FragmentOutput {
            @location(0) @blend_src(0) output0: vec4<f32>,
            @location(1) @blend_src(1) output1: vec4<f32>,
        }
        @fragment
        fn main() -> FragmentOutput { return FragmentOutput(vec4(0.0), vec4(1.0)); }
        ":
        Err(
            ValidationError::Type {
                source: TypeError::InvalidBlendSrc(
                    VaryingError::InvalidBlendSrcIndex {
                        location: 1,
                        blend_src: 1,
                    }
                ),
                ..
            },
        ),
        Capabilities::DUAL_SOURCE_BLENDING
    }

    // Using same blend_src several times.
    check_validation! {
        "
        enable dual_source_blending;
        struct FragmentOutput {
            @location(0) @blend_src(1) output0: vec4<f32>,
            @location(0) @blend_src(1) output1: vec4<f32>,
        }
        @fragment
        fn main() -> FragmentOutput { return FragmentOutput(vec4(0.0), vec4(1.0)); }
        ":
        Err(
            ValidationError::Type {
                source: TypeError::InvalidBlendSrc(
                    VaryingError::BindingCollisionBlendSrc { blend_src: 1 }
                ),
                ..
            },
        ),
        Capabilities::DUAL_SOURCE_BLENDING
    }

    // Two attributes, only one has blend_src
    check_validation! {
        "
        enable dual_source_blending;
        struct FragmentOutput {
            @location(0) @blend_src(0) output0: vec4<f32>,
            @location(1) output1: vec4<f32>,
        }
        @fragment
        fn main() -> FragmentOutput { return FragmentOutput(vec4(0.0), vec4(1.0)); }
        ":
        Err(
            ValidationError::Type {
                source: TypeError::InvalidBlendSrc(
                    VaryingError::IncompleteBlendSrcUsage {
                        present_blend_src: 0,
                    }
                ),
                ..
            },
        ),
        Capabilities::DUAL_SOURCE_BLENDING
    }

    // Single attribute using blend_src.
    check_validation! {
        "
            enable dual_source_blending;
            struct FragmentOutput {
                @location(0) @blend_src(1) output0: vec4<f32>,
            }
            @fragment
            fn main() -> FragmentOutput { return FragmentOutput(vec4(0.0)); }
            ":
        Err(
            ValidationError::Type {
                source: TypeError::InvalidBlendSrc(
                    VaryingError::IncompleteBlendSrcUsage{
                        present_blend_src: 1,
                    }
                ),
                ..
            },
        ),
        Capabilities::DUAL_SOURCE_BLENDING
    }

    // Mixed output types.
    check_validation! {
        "
            enable dual_source_blending;
            struct FragmentOutput {
                @location(0) @blend_src(0) output0: vec4<f32>,
                @location(0) @blend_src(1) output1: f32,
            }
            @fragment
            fn main() -> FragmentOutput { return FragmentOutput(vec4(0.0), 1.0); }
            ":
        Err(
            ValidationError::Type {
                source: TypeError::InvalidBlendSrc(
                    VaryingError::BlendSrcOutputTypeMismatch { .. }
                ),
                ..
            },
        ),
        Capabilities::DUAL_SOURCE_BLENDING
    }

    // Multiple entrypoints (regression test for https://github.com/gfx-rs/wgpu/issues/9111)
    check_validation! {
        "
            enable dual_source_blending;
            struct FragmentOutput {
                @location(0) @blend_src(0) output0: vec4<f32>,
                @location(0) @blend_src(1) output1: vec4<f32>,
            }
            @fragment
            fn fs1() -> FragmentOutput { return FragmentOutput(vec4(0.0), vec4(1.0)); }
            @fragment
            fn fs2() -> FragmentOutput { return FragmentOutput(vec4(0.0), vec4(1.0)); }
            ":
        Ok(_),
        Capabilities::DUAL_SOURCE_BLENDING
    }

    // @blend_src struct with no entry point should still be validated at the type level.
    check_validation! {
        "
        enable dual_source_blending;
        struct FragmentOutput {
            @location(0) @blend_src(0) output0: vec4<f32>,
        }
        ":
        Err(
            ValidationError::Type {
                source: TypeError::InvalidBlendSrc(
                    VaryingError::IncompleteBlendSrcUsage {
                        present_blend_src: 0,
                    }
                ),
                ..
            },
        ),
        Capabilities::DUAL_SOURCE_BLENDING
    }

    // First member has @location(1) without @blend_src, followed by two @blend_src members.
    check_validation! {
        "
        enable dual_source_blending;
        struct FragmentOutput {
            @location(1) output0: vec4<f32>,
            @location(0) @blend_src(0) output1: vec4<f32>,
            @location(0) @blend_src(1) output2: vec4<f32>,
        }
        @fragment
        fn main() -> FragmentOutput { return FragmentOutput(vec4(0.0), vec4(1.0), vec4(2.0)); }
        ":
        Err(
            ValidationError::Type {
                source: TypeError::InvalidBlendSrc(
                    VaryingError::InvalidBlendSrcWithOtherBindings { location: 1 }
                ),
                ..
            },
        ),
        Capabilities::DUAL_SOURCE_BLENDING
    }
}

#[test]
fn invalid_access() {
    check_validation! {
        r#"
            fn main() -> f32 {
                let a = array<f32, 3>(0., 1., 2.);
                return a[3];
            }
        "#:
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::Expression {
                source: naga::valid::ExpressionError::IndexOutOfBounds(_, _),
                ..
            },
            ..
        })
    }
}

#[test]
fn valid_access() {
    check_validation! {
        "
        fn vector_by_value(v: vec4<i32>, i: i32) -> i32 {
            return v[i];
        }
        ",
        "
        fn matrix_dynamic(m: mat4x4<f32>, i: i32, j: i32) -> f32 {
            var temp: mat4x4<f32> = m;
            // Dynamically indexing the column vector applies
            // `Access` to a `ValuePointer`.
            return temp[i][j];
        }
        ",
        "
        fn main() {
            var v: vec4<f32> = vec4<f32>(1.0, 1.0, 1.0, 1.0);
            let pv = &v;
            let a = (*pv)[3];
        }
        ":
        Ok(_)
    }

    check_validation! {
        "
        fn matrix_by_value(m: mat4x4<f32>, i: i32) -> vec4<f32> {
            return m[i];
        }
        ":
        Ok(_)
    }
}

#[test]
fn invalid_local_vars() {
    check_validation! {
        "
        struct Unsized { data: array<f32> }
        fn local_ptr_dynamic_array(okay: ptr<storage, Unsized>) {
            var not_okay: ptr<storage, array<f32>> = &(*okay).data;
        }
        ":
        Err(valid::ValidationError::Function {
            source: valid::FunctionError::LocalVariable {
                name: local_var_name,
                source: valid::LocalVariableError::InvalidType(_),
                ..
            },
            ..
        })
        if local_var_name == "not_okay"
    }

    check_validation! {
        "
        fn f() {
            var x: atomic<u32>;
        }
        ":
        Err(valid::ValidationError::Function {
            source: valid::FunctionError::LocalVariable {
                name: local_var_name,
                source: valid::LocalVariableError::InvalidType(_),
                ..
            },
            ..
        })
        if local_var_name == "x"
    }

    // Rejected in statement lowering
    // There is a similar validator test in `validation.rs`.
    check(
        "
        override len: u32;
        var<workgroup> arr: array<u32, len>;
        fn f() {
            let x: array<u32, len> = arr;
        }
        ",
        r#"error: type `x` is not constructible
  ┌─ wgsl:5:17
  │
5 │             let x: array<u32, len> = arr;
  │                 ^ type is not constructible

"#,
    );
}

#[test]
fn invalid_zero_value_constructors() {
    // There are similar validator tests in `validation.rs`.

    // Rejected in constructor lowering
    check(
        "
        fn f() {
            let x = array<u32>();
        }
        ",
        r#"error: type `array<u32>` is not constructible
  ┌─ wgsl:3:21
  │
3 │             let x = array<u32>();
  │                     ^^^^^^^^^^ type is not constructible

"#,
    );

    // Rejected in constructor lowering
    check(
        "
        override len: u32;
        fn f() {
            let x = array<u32, len>();
        }
        ",
        r#"error: type `array<u32, len>` is not constructible
  ┌─ wgsl:4:21
  │
4 │             let x = array<u32, len>();
  │                     ^^^^^^^^^^^^^^^ type is not constructible

"#,
    );

    // Rejected in constructor lowering
    check(
        "
        fn f() {
            let x = array<u32>(0, 1, 2);
        }
        ",
        r#"error: type `array<u32>` is not constructible
  ┌─ wgsl:3:21
  │
3 │             let x = array<u32>(0, 1, 2);
  │                     ^^^^^^^^^^ type is not constructible

"#,
    );

    // Rejected in constructor lowering
    check(
        "
        struct Unsized { data: array<f32> }
        fn main() {
            var not_okay: Unsized = Unsized();
        }
        ",
        r#"error: type `Unsized` is not constructible
  ┌─ wgsl:4:37
  │
4 │             var not_okay: Unsized = Unsized();
  │                                     ^^^^^^^ type is not constructible

"#,
    );
}

#[test]
fn invalid_runtime_sized_arrays() {
    // You can't have structs whose last member is an unsized struct. An unsized
    // array may only appear as the last member of a struct used directly as a
    // variable's store type.
    check_validation! {
        "
        struct Unsized {
            arr: array<f32>
        }

        struct Outer {
            legit: i32,
            _unsized: Unsized
        }

        @group(0) @binding(0) var<storage> outer: Outer;

        fn fetch(i: i32) -> f32 {
           return outer._unsized.arr[i];
        }
        ":
        Err(naga::valid::ValidationError::Type {
            name: struct_name,
            source: naga::valid::TypeError::InvalidDynamicArray(member_name, _),
            ..
        })
        if struct_name == "Outer" && member_name == "_unsized"
    }
}

#[test]
fn select() {
    let snapshots = [
        (
            "
        fn select_pointers(which: bool) -> i32 {
            var x: i32 = 1;
            var y: i32 = 2;
            let p = select(&x, &y, which);
            return *p;
        }
        ",
            "\
error: unexpected argument type for `select` call
  ┌─ wgsl:5:28
  │
5 │             let p = select(&x, &y, which);
  │                            ^^ this value of type `ptr<function, i32>`
  │
  = note: expected a scalar or a `vecN` of scalars

",
        ),
        (
            "
        fn select_arrays(which: bool) -> i32 {
            var x: array<i32, 4>;
            var y: array<i32, 4>;
            let s = select(x, y, which);
            return s[0];
        }
        ",
            "\
error: unexpected argument type for `select` call
  ┌─ wgsl:5:28
  │
5 │             let s = select(x, y, which);
  │                            ^ this value of type `array<i32, 4>`
  │
  = note: expected a scalar or a `vecN` of scalars

",
        ),
        (
            "
        struct S { member: i32 }
        fn select_structs(which: bool) -> S {
            var x: S = S(1);
            var y: S = S(2);
            let s = select(x, y, which);
            return s;
        }
        ",
            "\
error: unexpected argument type for `select` call
  ┌─ wgsl:6:28
  │
6 │             let s = select(x, y, which);
  │                            ^ this value of type `S`
  │
  = note: expected a scalar or a `vecN` of scalars

",
        ),
        (
            "
        @compute @workgroup_size(1, 1)
        fn main() {
            // Bad: `9001` isn't a `bool`.
            _ = select(1, 2, 9001);
        }
        ",
            "\
error: Expected boolean expression for condition argument of `select`, got something else
  ┌─ wgsl:5:17
  │
5 │             _ = select(1, 2, 9001);
  │                 ^^^^^^ see msg

",
        ),
        (
            "
        @compute @workgroup_size(1, 1)
        fn main() {
            // Bad: `bool` and abstract int args. don't match.
            _ = select(true, 1, false);
        }
        ",
            "\
error: type mismatch for reject and accept values in `select` call
  ┌─ wgsl:5:24
  │
5 │             _ = select(true, 1, false);
  │                        ^^^^  ^ accept value of type `{AbstractInt}`
  │                        │\x20\x20\x20\x20\x20\x20
  │                        reject value of type `bool`

",
        ),
        (
            "
        const cond: array<u32, 4> = array<u32, 4>();
        @compute @workgroup_size(1, 1)
        fn main() {
            // Bad: `cond` is an `array`, not a `bool` or a `vecN<bool>`.
            _ = select(vec4(0u), vec4(1u), cond);
        }
        ",
            "\
error: Expected boolean vector for condition arg., got something else
  ┌─ wgsl:6:17
  │
6 │             _ = select(vec4(0u), vec4(1u), cond);
  │                 ^^^^^^ see msg

",
        ),
        (
            "
        struct S { member: bool }
        const cond: S = S(true);
        @compute @workgroup_size(1, 1)
        fn main() {
            // Bad: `cond` is a `struct`, not a `bool` or a `vecN<bool>`.
            _ = select(vec2(0u), vec2(1u), cond);
        }
        ",
            "\
error: Expected boolean vector for condition arg., got something else
  ┌─ wgsl:7:17
  │
7 │             _ = select(vec2(0u), vec2(1u), cond);
  │                 ^^^^^^ see msg

",
        ),
        (
            "
        @compute @workgroup_size(1, 1)
        fn main() {
            // Bad: the condition is a matrix, not a `bool` or a `vecN<bool>`.
            _ = select(vec2(0.0f), vec2(1.0f), mat2x2f(1, 1, 1, 1));
        }
        ",
            "\
error: Expected boolean vector for condition arg., got something else
  ┌─ wgsl:5:17
  │
5 │             _ = select(vec2(0.0f), vec2(1.0f), mat2x2f(1, 1, 1, 1));
  │                 ^^^^^^ see msg

",
        ),
        (
            "
        const values: array<i32, 4> = array<i32, 4>(1, 2, 3, 4);
        @compute @workgroup_size(1, 1)
        fn main() {
            // Bad: `array` reject and accept values, even as const-expressions.
            _ = select(values, values, true);
        }
        ",
            "\
error: unexpected argument type for `select` call
  ┌─ wgsl:6:24
  │
6 │             _ = select(values, values, true);
  │                        ^^^^^^ this value of type `array<i32, 4>`
  │
  = note: expected a scalar or a `vecN` of scalars

",
        ),
    ];

    for (input, snapshot) in snapshots {
        check(input, snapshot);
    }
}

#[test]
fn missing_default_case() {
    check_validation! {
        "
        fn test_missing_default_case() {
          switch(0) {
            case 0: {}
          }
        }
        ":
        Err(
            naga::valid::ValidationError::Function {
                source: naga::valid::FunctionError::MissingDefaultCase,
                ..
            },
        )
    }
}

#[test]
fn wrong_access_mode() {
    // The assignments to `global.i` should be forbidden, because they are in
    // variables whose access mode is `read`, not `read_write`.
    check_validation! {
        "
            struct Globals {
                i: i32
            }

            @group(0) @binding(0)
            var<storage> globals: Globals;

            fn store(v: i32) {
                globals.i = v;
            }
        ",
        "
            struct Globals {
                i: i32
            }

            @group(0) @binding(0)
            var<uniform> globals: Globals;

            fn store(v: i32) {
                globals.i = v;
            }
        ":
        Err(
            naga::valid::ValidationError::Function {
                name,
                source: naga::valid::FunctionError::InvalidStorePointer(_),
                ..
            },
        )
            if name == "store"
    }
}

#[test]
fn io_shareable_types() {
    for numeric in "i32 u32 f32".split_whitespace() {
        let types = format!("{numeric} vec2<{numeric}> vec3<{numeric}> vec4<{numeric}>");
        for ty in types.split_whitespace() {
            check_one_validation! {
                &format!("@vertex
                          fn f(@location(0) arg: {ty}) -> @builtin(position) vec4<f32>
                          {{ return vec4<f32>(0.0); }}"),
                Ok(_module)
            }
        }
    }

    for ty in "bool
               vec2<bool> vec3<bool> vec4<bool>
               array<f32,4>
               mat2x2<f32>
               ptr<function,f32>"
        .split_whitespace()
    {
        check_one_validation! {
            &format!("@vertex
                          fn f(@location(0) arg: {ty}) -> @builtin(position) vec4<f32>
                          {{ return vec4<f32>(0.0); }}"),
            Err(
                naga::valid::ValidationError::EntryPoint {
                    stage: naga::ShaderStage::Vertex,
                    name,
                    source: naga::valid::EntryPointError::Argument(
                        0,
                        naga::valid::VaryingError::NotIOShareableType(
                            _,
                        ),
                    ),
                },
            )
            if name == "f"
        }
    }
}

#[test]
fn host_shareable_types() {
    // Host-shareable, constructible types.
    let types = "i32 u32 f32
                 vec2<i32> vec3<u32> vec4<f32>
                 mat4x4<f32>
                 array<mat4x4<f32>,4>
                 AStruct";
    for ty in types.split_whitespace() {
        check_one_validation! {
            &format!("struct AStruct {{ member: array<mat4x4<f32>, 8> }};
                      @group(0) @binding(0) var<uniform> ubuf: {ty};
                      @group(0) @binding(1) var<storage> sbuf: {ty};"),
            Ok(_module)
        }
    }

    // Host-shareable but not constructible types.
    let types = "atomic<i32> atomic<u32>
                 array<atomic<u32>,4>
                 array<u32>
                 AStruct";
    for ty in types.split_whitespace() {
        check_one_validation! {
            &format!("struct AStruct {{ member: array<atomic<u32>, 8> }};
                      @group(0) @binding(1) var<storage> sbuf: {ty};"),
            Ok(_module)
        }
    }

    // Types that are neither host-shareable nor constructible.
    for ty in "bool ptr<storage,i32>".split_whitespace() {
        check_one_validation! {
            &format!("@group(0) @binding(0) var<storage> sbuf: {ty};"),
            Err(
                naga::valid::ValidationError::GlobalVariable {
                    name,
                    handle: _,
                    source: naga::valid::GlobalVariableError::MissingTypeFlags { .. },
                },
            )
            if name == "sbuf"
        }

        check_one_validation! {
            &format!("@group(0) @binding(0) var<uniform> ubuf: {ty};"),
            Err(naga::valid::ValidationError::GlobalVariable {
                    name,
                    handle: _,
                    source: naga::valid::GlobalVariableError::MissingTypeFlags { .. },
                },
            )
            if name == "ubuf"
        }
    }
}

#[test]
fn var_init() {
    check_validation! {
        "
        var<workgroup> initialized: u32 = 0u;
        ":
        Err(
            naga::valid::ValidationError::GlobalVariable {
                source: naga::valid::GlobalVariableError::InitializerNotAllowed(naga::AddressSpace::WorkGroup),
                ..
            },
        )
    }
}

#[test]
fn misplaced_break_if() {
    check(
        "
        fn test_misplaced_break_if() {
            loop {
                break if true;
            }
        }
        ",
        r###"error: A break if is only allowed in a continuing block
  ┌─ wgsl:4:17
  │
4 │                 break if true;
  │                 ^^^^^^^^ not in a continuing block

"###,
    );
}

#[test]
fn break_if_bad_condition() {
    check_validation! {
        "
        fn test_break_if_bad_condition() {
            loop {
                continuing {
                    break if 1;
                }
            }
        }
        ":
        Err(
            naga::valid::ValidationError::Function {
                source: naga::valid::FunctionError::InvalidIfType(_),
                ..
            },
        )
    }
}

#[test]
fn swizzle_assignment_repeated_component() {
    check(
        "
        fn f() {
            var v = vec4(0);
            v.xx = vec2(1);
        }
    ",
        r###"error: invalid left-hand side of assignment
  ┌─ wgsl:4:13
  │
4 │             v.xx = vec2(1);
  │             ^^^^ cannot assign to this expression
  │
  = note: a swizzle that is assigned to must not repeat a component

"###,
    );
}

#[test]
fn swizzle_assignment_repeated_component_chained() {
    check(
        "
        fn f() {
            var v = vec4(0);
            v.xxyy.xy = vec2(1);
        }
    ",
        r###"error: invalid left-hand side of assignment
  ┌─ wgsl:4:13
  │
4 │             v.xxyy.xy = vec2(1);
  │             ^^^^^^^^^ cannot assign to this expression
  │
  = note: a swizzle that is assigned to must not repeat a component

"###,
    );
}

#[test]
fn swizzle_assignment_component_mismatch() {
    check(
        "
        fn f() {
            var v = vec4f();
            v.xy = vec3f();
        }
    ",
        r###"error: expected `vec2<f32>`, found `vec3<f32>`
  ┌─ wgsl:4:13
  │
4 │             v.xy = vec3f();
  │             ^^^^   ^^^^^^^ this expression has type `vec3<f32>`
  │             │       
  │             a value of type `vec2<f32>` is required here

"###,
    );
}

#[test]
fn swizzle_assignment_type_mismatch() {
    check(
        "
        fn f() {
            var v = vec4f();
            v.xy = vec2i();
        }
    ",
        r###"error: expected `vec2<f32>`, found `vec2<i32>`
  ┌─ wgsl:4:13
  │
4 │             v.xy = vec2i();
  │             ^^^^   ^^^^^^^ this expression has type `vec2<i32>`
  │             │       
  │             a value of type `vec2<f32>` is required here

"###,
    );
}

#[test]
fn swizzle_assignment_to_value() {
    check(
        "
        const c = vec4f();

        fn f() {
            c.xyz = vec3(0.0);
        }
    ",
        r###"error: invalid left-hand side of assignment
  ┌─ wgsl:5:13
  │
5 │             c.xyz = vec3(0.0);
  │             ^^^^^ cannot assign to this expression

"###,
    );
}

#[test]
fn swizzle_assignment_to_let() {
    check(
        "
        fn f() {
            let v = vec4f();
            v.xyz = vec3(0.0);
        }
    ",
        r###"error: invalid left-hand side of assignment
  ┌─ wgsl:3:17
  │
3 │             let v = vec4f();
  │                 ^ this is an immutable binding
4 │             v.xyz = vec3(0.0);
  │             ^^^^^ cannot assign to this expression
  │
  = note: consider declaring `v` with `var` instead of `let`

"###,
    );
}

#[test]
fn swizzle_view_index_out_of_bounds() {
    check(
        "
        fn f() {
            var v = vec4u();
            v.zy[2] = 1u;
        }
    ",
        r###"error: index `2` is out of bounds for a swizzle of 2 components
  ┌─ wgsl:4:18
  │
4 │             v.zy[2] = 1u;
  │                  ^ out of bounds index

"###,
    );
}

#[test]
fn swizzle_view_negative_index() {
    check(
        "
        fn f() {
            var v = vec4u();
            v.zy[-1] = 1u;
        }
    ",
        r###"error: index `-1` is out of bounds for a swizzle of 2 components
  ┌─ wgsl:4:18
  │
4 │             v.zy[-1] = 1u;
  │                  ^^ out of bounds index

"###,
    );
}

#[test]
fn swizzle_view_component_out_of_bounds() {
    check(
        "
        fn f() {
            var v = vec4u();
            v.zy.z = 1u;
        }
    ",
        r###"error: invalid field accessor `z`
  ┌─ wgsl:4:18
  │
4 │             v.zy.z = 1u;
  │                  ^ invalid accessor

"###,
    );
}

#[test]
fn swizzle_view_address_of() {
    check(
        "
        fn f() {
            var v = vec4f();
            let p = &v.xy;
        }
    ",
        r###"error: the operand of the `&` operator must be a reference
  ┌─ wgsl:4:21
  │
4 │             let p = &v.xy;
  │                     ^^^^^ expression is not a reference

"###,
    );
}

#[test]
fn swizzle_view_component_address_of() {
    check(
        "
        fn f() {
            var v = vec4f();
            let p = &v.xy.x;
        }
    ",
        r###"error: cannot take the address of a vector component
  ┌─ wgsl:4:22
  │
4 │             let p = &v.xy.x;
  │                      ^^^^^^ invalid operand for address-of

"###,
    );
}

#[test]
fn swizzle_assignment() {
    check_success(
        "
        fn f(p: ptr<function, vec4u>, i: u32) {
            var v = vec4u();
            v.xy = vec2(1);
            v.zx = vec2u(1, 2);
            v.xyzw = vec4(1);
            v.wzyx += vec4(1);
            v.yz.yx = vec2(1);
            v.xxyy.zxy.xy = vec2(1);
            v.xx.x = 1;
            v.zy[1] = 1;
            v.xx[i] = 1;
            v.zx.y++;
            p.xy = vec2(1);
            (*p).zw *= 2;
            p.yz.x = 1;
        }
    ",
    );
}

#[test]
fn binary_statement() {
    check(
        "
        fn f() {
            3 + 5;
        }
    ",
        r###"error: expected statement, found "3"
  ┌─ wgsl:3:13
  │
3 │             3 + 5;
  │             ^ expected statement

"###,
    );
}

#[test]
fn assign_to_expr() {
    check(
        "
        fn f() {
            3 + 5 = 10;
        }
        ",
        r###"error: expected statement, found "3"
  ┌─ wgsl:3:13
  │
3 │             3 + 5 = 10;
  │             ^ expected statement

"###,
    );
}

#[test]
fn assign_to_let() {
    check(
        "
        fn f() {
            let a = 10;
	        a = 20;
        }
        ",
        r###"error: invalid left-hand side of assignment
  ┌─ wgsl:3:17
  │
3 │             let a = 10;
  │                 ^ this is an immutable binding
4 │             a = 20;
  │             ^ cannot assign to this expression
  │
  = note: consider declaring `a` with `var` instead of `let`

"###,
    );

    check(
        "
        fn f() {
            let a = array(1, 2);
			a[0] = 1;
        }
        ",
        r###"error: invalid left-hand side of assignment
  ┌─ wgsl:3:17
  │
3 │             let a = array(1, 2);
  │                 ^ this is an immutable binding
4 │             a[0] = 1;
  │             ^^^^ cannot assign to this expression
  │
  = note: consider declaring `a` with `var` instead of `let`

"###,
    );

    check(
        "
        struct S { a: i32 }

        fn f() {
            let a = S(10);
	        a.a = 20;
        }
        ",
        r###"error: invalid left-hand side of assignment
  ┌─ wgsl:5:17
  │
5 │             let a = S(10);
  │                 ^ this is an immutable binding
6 │             a.a = 20;
  │             ^^^ cannot assign to this expression
  │
  = note: consider declaring `a` with `var` instead of `let`

"###,
    );
}

#[test]
fn recursive_function() {
    check(
        "
        fn f() {
            f();
        }
        ",
        r###"error: declaration of `f` is recursive
  ┌─ wgsl:2:12
  │
2 │         fn f() {
  │            ^
3 │             f();
  │             ^ uses itself here

"###,
    );
}

#[test]
fn cyclic_function() {
    check(
        "
        fn f() {
            g();
        }
        fn g() {
            f();
        }
        ",
        r###"error: declaration of `f` is cyclic
  ┌─ wgsl:2:12
  │
2 │         fn f() {
  │            ^
3 │             g();
  │             ^ uses `g`
4 │         }
5 │         fn g() {
  │            ^
6 │             f();
  │             ^ ending the cycle

"###,
    );
}

#[test]
fn switch_signed_unsigned_mismatch() {
    check(
        "
        fn x(y: u32) {
            switch y {
                case 1i: {}
            }
        }
        ",
        r###"error: invalid `switch` case selector value
  ┌─ wgsl:4:22
  │
4 │                 case 1i: {}
  │                      ^^ `switch` case selector must have the same type as the `switch` selector expression

"###,
    );

    check(
        "
        fn x(y: i32) {
            switch y {
                case 1u: {}
            }
        }
        ",
        r###"error: invalid `switch` case selector value
  ┌─ wgsl:4:22
  │
4 │                 case 1u: {}
  │                      ^^ `switch` case selector must have the same type as the `switch` selector expression

"###,
    );
}

#[test]
fn switch_invalid_type() {
    check(
        "
        fn x(y: f32) {
            switch y {
                case 1: {}
            }
        }
        ",
        r###"error: invalid `switch` selector
  ┌─ wgsl:3:20
  │
3 │             switch y {
  │                    ^ `switch` selector must be a scalar integer

"###,
    );

    check(
        "
        fn x(y: vec2<i32>) {
            switch y {
                case 1: {}
            }
        }
        ",
        r###"error: invalid `switch` selector
  ┌─ wgsl:3:20
  │
3 │             switch y {
  │                    ^ `switch` selector must be a scalar integer

"###,
    );

    check(
        "
        fn x() {
            switch 0 {
                case 1.0: {}
            }
        }
    ",
        r###"error: invalid `switch` case selector value
  ┌─ wgsl:4:22
  │
4 │                 case 1.0: {}
  │                      ^^^ `switch` case selector must be a scalar integer const expression

"###,
    );
}

#[test]
fn switch_non_const_case() {
    check(
        "
        fn x(y: i32) {
            switch 0 {
                case y: {}
            }
        }
    ",
        r###"error: invalid `switch` case selector value
  ┌─ wgsl:4:22
  │
4 │                 case y: {}
  │                      ^ `switch` case selector must be a scalar integer const expression

"###,
    );
}

#[test]
fn function_returns_void() {
    check(
        "
        fn x() {
	        let a = vec2<f32>(1.0, 2.0);
        }

        fn b() {
	        let a = x();
        }
    ",
        r###"error: function does not return any value
  ┌─ wgsl:7:18
  │
7 │             let a = x();
  │                     ^^^
  │
  = note: perhaps you meant to call the function in a separate statement?

"###,
    )
}

#[test]
fn function_must_use_unused() {
    check(
        r#"
@must_use
fn use_me(a: i32) -> i32 {
  return 10;
}

fn useless() -> i32 {
  use_me(1);
  return 0;
}
"#,
        r#"error: unused return value from function annotated with @must_use
  ┌─ wgsl:8:3
  │
8 │   use_me(1);
  │   ^^^^^^
  │
  = note: function 'use_me' is declared with `@must_use` attribute
  = note: use a phony assignment or declare a value using the function call as the initializer

"#,
    );
}

#[test]
fn function_must_use_returns_void() {
    check(
        r#"
@must_use
fn use_me(a: i32) {
  let x = a;
}
"#,
        r#"error: function annotated with @must_use but does not return any value
  ┌─ wgsl:2:2
  │
2 │ @must_use
  │  ^^^^^^^^
3 │ fn use_me(a: i32) {
  │    ^^^^^^^^^^^^^^
  │
  = note: declare a return type or remove the attribute

"#,
    );
}

#[test]
fn function_must_use_repeated() {
    check(
        r#"
@must_use
@must_use
fn use_me(a: i32) -> i32 {
  return 10;
}
"#,
        r#"error: repeated attribute: `must_use`
  ┌─ wgsl:3:2
  │
3 │ @must_use
  │  ^^^^^^^^ repeated attribute

"#,
    );
}

#[test]
fn struct_member_must_use() {
    check(
        r#"
struct S {
  @must_use a: i32,
}
"#,
        r#"error: unknown attribute: `must_use`
  ┌─ wgsl:3:4
  │
3 │   @must_use a: i32,
  │    ^^^^^^^^ unknown attribute

"#,
    )
}

#[test]
fn global_var_must_use() {
    check(
        r#"
@must_use
@group(0)
@binding(0)
var<storage> x : array<u32>;
"#,
        r#"error: attribute `@must_use` is only valid on function declarations
  ┌─ wgsl:2:2
  │
2 │ @must_use
  │  ^^^^^^^^
  │
  = note: place `@must_use` on a function declaration with a return type

"#,
    )
}

#[test]
fn resource_binding_on_non_var() {
    check(
        r#"
@group(0) @binding(0)

struct A {
}
"#,
        r#"error: attributes `@group` and `@binding` are only valid on `var` declarations
  ┌─ wgsl:2:2
  │
2 │ @group(0) @binding(0)
  │  ^^^^^     ^^^^^^^

"#,
    );

    check(
        r#"
@binding(1) @group(0) @compute @workgroup_size(1)
fn main() {}
"#,
        r#"error: attributes `@group` and `@binding` are only valid on `var` declarations
  ┌─ wgsl:2:2
  │
2 │ @binding(1) @group(0) @compute @workgroup_size(1)
  │  ^^^^^^^     ^^^^^

"#,
    );
}

#[test]
fn function_param_redefinition_as_param() {
    check(
        "
        fn x(a: f32, a: vec2<f32>) {}
    ",
        "error: redefinition of `a`
  ┌─ wgsl:2:14
  │
2 │         fn x(a: f32, a: vec2<f32>) {}
  │              ^       ^ redefinition of `a`
  │              │\x20\x20\x20\x20\x20\x20\x20\x20
  │              previous definition of `a`

",
    )
}

#[test]
fn function_param_redefinition_as_local() {
    check(
        "
        fn x(a: f32) {
			let a = 0.0;
		}
    ",
        r###"error: redefinition of `a`
  ┌─ wgsl:2:14
  │
2 │         fn x(a: f32) {
  │              ^ previous definition of `a`
3 │             let a = 0.0;
  │                 ^ redefinition of `a`

"###,
    )
}

#[test]
fn struct_redefinition() {
    check(
        "
        struct Foo { a: u32 };
        struct Foo { a: u32 };
    ",
        "error: redefinition of `Foo`
  ┌─ wgsl:2:16
  │
2 │         struct Foo { a: u32 };
  │                ^^^ previous definition of `Foo`
3 │         struct Foo { a: u32 };
  │                ^^^ redefinition of `Foo`

",
    );
}

#[test]
fn struct_member_redefinition() {
    check(
        "
        struct A {
            a: f32,
            a: f32,
        }
    ",
        r###"error: redefinition of `a`
  ┌─ wgsl:3:13
  │
3 │             a: f32,
  │             ^ previous definition of `a`
4 │             a: f32,
  │             ^ redefinition of `a`

"###,
    )
}

#[test]
fn function_must_return_value() {
    check_validation!(
        "fn func() -> i32 {
        }":
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::InvalidReturnType { .. },
            ..
        })
    );
    check_validation!(
        "fn func(x: i32) -> i32 {
            let y = x + 10;
        }":
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::InvalidReturnType { .. },
            ..
        })
    );
}

#[test]
fn constructor_type_error_span() {
    check(
        "
        fn unfortunate() {
            var a: array<i32, 1> = array<i32, 1>(1.0);
        }
    ",
        "error: automatic conversions cannot convert `{AbstractFloat}` to `i32`
  ┌─ wgsl:3:36
  │
3 │             var a: array<i32, 1> = array<i32, 1>(1.0);
  │                                    ^^^^^^^^^^^^^ ^^^ this expression has type {AbstractFloat}
  │                                    │\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20
  │                                    a value of type i32 is required here

",
    )
}

#[test]
fn global_initialization_type_mismatch() {
    check(
        "
        var<private> a: vec2<f32> = vec2<i32>(1i, 2i);
    ",
        r###"error: the type of `a` is expected to be `vec2<f32>`, but got `vec2<i32>`
  ┌─ wgsl:2:22
  │
2 │         var<private> a: vec2<f32> = vec2<i32>(1i, 2i);
  │                      ^ definition of `a`

"###,
    )
}

#[test]
fn binding_array_local() {
    check_validation! {
        "enable wgpu_binding_array;
         fn f() { var x: binding_array<sampler, 4>; }":
        Err(_)
    }
}

#[test]
fn binding_array_private() {
    check_validation! {
        "enable wgpu_binding_array;
         var<private> x: binding_array<sampler, 4>;":
        Err(_)
    }
}

#[test]
fn binding_array_non_struct() {
    check_validation! {
        "enable wgpu_binding_array;
         var<storage> x: binding_array<i32, 4>;":
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::BindingArrayBaseTypeNotStruct(_),
            ..
        })
    }

    check_validation! {
        r#"
            enable wgpu_ray_query;
            enable wgpu_binding_array;
            @group(0) @binding(0)
            var<storage> ray_query_array: binding_array<ray_query, 10>;
        "#:
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::BindingArrayBaseTypeNotStruct(_),
            ..
        }),
        Capabilities::RAY_QUERY
    }
}

#[test]
fn compaction_preserves_spans() {
    let source = r#"
        fn f() {
           var a: i32 = -(-(-(-42i)));
           var x: array<i32,1>;
           var y = x[1.0];
        }
        @compute @workgroup_size(1)
        fn main() {
            f();
        }
    "#;
    // The error span should be on `x[1.0]`, which is at characters 108..114.
    let mut module = naga::front::wgsl::parse_str(source).expect("source ought to parse");
    naga::compact::compact(&mut module, KeepUnused::No);
    let err = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .expect_err("source ought to fail validation");

    // Ideally this would all just be a `matches!` with a big pattern,
    // but the `Span` API is full of opaque structs.
    let mut spans = err.spans();

    // The first span is the whole function.
    let _ = spans.next().expect("error should have at least one span");

    // The second span is the invalid indexing expression.
    let dest_span = spans
        .next()
        .expect("error should have at least two spans")
        .0;
    if !matches!(
        dest_span.to_range(),
        Some(core::ops::Range {
            start: 108,
            end: 114
        })
    ) {
        panic!("Error message has wrong span:\n\n{err:#?}");
    }
}

#[test]
fn limit_braced_statement_nesting() {
    let too_many_braces = "fn f() {{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{";

    let expected_diagnostic = r###"error: brace nesting limit reached
  ┌─ wgsl:1:135
  │
1 │ fn f() {{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{
  │                                                                                                                                       ^ limit reached at this brace
  │
  = note: nesting limit is currently set to 127

"###;

    // In debug builds, we might actually overflow the stack before exercising this error case,
    // depending on the platform and the `RUST_MIN_STACK` env. var. Use a thread with a custom
    // stack size that works on all platforms.
    std::thread::Builder::new()
        .stack_size(1024 * 1024 * 2 /* MB */)
        .spawn(|| check(too_many_braces, expected_diagnostic))
        .unwrap()
        .join()
        .unwrap()
}

#[test]
fn too_many_unclosed_loops() {
    let too_many_braces = "fn f() {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
       loop {
           ";

    let expected_diagnostic = r###"error: brace nesting limit reached
    ┌─ wgsl:128:13
    │
128 │        loop {
    │             ^ limit reached at this brace
    │
    = note: nesting limit is currently set to 127

"###;

    // In debug builds, we might actually overflow the stack before exercising this error case,
    // depending on the platform and the `RUST_MIN_STACK` env. var. Use a thread with a custom
    // stack size that works on all platforms.
    std::thread::Builder::new()
        .stack_size(1024 * 1024 * 2 /* MB */)
        .spawn(|| check(too_many_braces, expected_diagnostic))
        .unwrap()
        .join()
        .unwrap()
}

#[test]
fn local_const_wrong_type() {
    check(
        "
        fn f() {
            const c: i32 = 5u;
        }
        ",
        r###"error: the type of `c` is expected to be `i32`, but got `u32`
  ┌─ wgsl:3:19
  │
3 │             const c: i32 = 5u;
  │                   ^ definition of `c`

"###,
    );
}

#[test]
fn local_const_from_let() {
    check(
        "
        fn f() {
            let a = 5;
            const c = a;
        }
        ",
        r###"error: this operation is not supported in a const context
  ┌─ wgsl:4:23
  │
4 │             const c = a;
  │                       ^ operation not supported here

"###,
    );
}

#[test]
fn local_const_from_var() {
    check(
        "
        fn f() {
            var a = 5;
            const c = a;
        }
        ",
        r###"error: this operation is not supported in a const context
  ┌─ wgsl:4:23
  │
4 │             const c = a;
  │                       ^ operation not supported here

"###,
    );
}

#[test]
fn local_const_from_override() {
    check(
        "
        override o: i32;
        fn f() {
            const c = o;
        }
        ",
        r###"error: Unexpected override-expression
  ┌─ wgsl:4:23
  │
4 │             const c = o;
  │                       ^ see msg

"###,
    );
}

#[test]
fn local_const_from_global_var() {
    check(
        "
        var v: i32;
        fn f() {
            const c = v;
        }
        ",
        r###"error: Unexpected runtime-expression
  ┌─ wgsl:4:23
  │
4 │             const c = v;
  │                       ^ see msg

"###,
    );
}

#[test]
fn only_one_swizzle_type() {
    check(
        "
        const ok1 = vec2(0.0, 0.0).xy;
        const ok2 = vec2(0.0, 0.0).rg;
        const err = vec2(0.0, 0.0).xg;
        ",
        r###"error: invalid field accessor `xg`
  ┌─ wgsl:4:36
  │
4 │         const err = vec2(0.0, 0.0).xg;
  │                                    ^^ invalid accessor

"###,
    );
}

#[test]
fn swizzle_oob() {
    // 3-component swizzle from const vec2
    check(
        "
        @compute @workgroup_size(1)
        fn main() {
            const v = vec2<i32>();
            let r : vec3<i32> = v.xyz;
        }
        ",
        r###"error: invalid field accessor `xyz`
  ┌─ wgsl:5:35
  │
5 │             let r : vec3<i32> = v.xyz;
  │                                   ^^^ invalid accessor

"###,
    );

    // 4-component swizzle from non-const vec3
    check(
        "
        @compute @workgroup_size(1)
        fn main() {
            var v = vec3<i32>();
            let r : vec4<i32> = v.xyzw;
        }
        ",
        r###"error: invalid field accessor `xyzw`
  ┌─ wgsl:5:35
  │
5 │             let r : vec4<i32> = v.xyzw;
  │                                   ^^^^ invalid accessor

"###,
    );
}

#[test]
fn const_assert_must_be_const() {
    check(
        "
        fn foo() {
            let a = 5;
            const_assert a != 0;
        }
        ",
        r###"error: this operation is not supported in a const context
  ┌─ wgsl:4:26
  │
4 │             const_assert a != 0;
  │                          ^ operation not supported here

"###,
    );
}

#[test]
fn const_assert_must_be_bool() {
    check(
        "
            const_assert(5); // 5 is not bool
        ",
        r###"error: must be a const-expression that resolves to a `bool`
  ┌─ wgsl:2:26
  │
2 │             const_assert(5); // 5 is not bool
  │                          ^ must resolve to `bool`

"###,
    );
}

#[test]
fn const_assert_must_be_bool_composite() {
    check(
        "
            const_assert(vec2i());
        ",
        r###"error: must be a const-expression that resolves to a `bool`
  ┌─ wgsl:2:26
  │
2 │             const_assert(vec2i());
  │                          ^^^^^^^ must resolve to `bool`

"###,
    );

    check(
        "
            fn foo() {
                const_assert vec2(true, false);
            }
        ",
        r###"error: must be a const-expression that resolves to a `bool`
  ┌─ wgsl:3:30
  │
3 │                 const_assert vec2(true, false);
  │                              ^^^^^^^^^^^^^^^^^ must resolve to `bool`

"###,
    );
}

#[test]
fn const_assert_failed() {
    check(
        "
            const_assert(false);
        ",
        r###"error: `const_assert` failure
  ┌─ wgsl:2:26
  │
2 │             const_assert(false);
  │                          ^^^^^ evaluates to `false`

"###,
    );
}

#[test]
fn reject_utf8_bom() {
    check(
        "\u{FEFF}fn main() {}",
        r#"error: expected global item (`struct`, `const`, `var`, `alias`, `fn`, `diagnostic`, `enable`, `requires`, `;`) or the end of the file, found "\u{feff}"
  ┌─ wgsl:1:1
  │
1 │ ﻿fn main() {}
  │  expected global item (`struct`, `const`, `var`, `alias`, `fn`, `diagnostic`, `enable`, `requires`, `;`) or the end of the file

"#,
    );
}

#[test]
fn matrix_vector_pointers() {
    check(
        "fn foo() {
            var v: vec2<f32>;
            let p = &v[0];
        }",
        r#"error: cannot take the address of a vector component
  ┌─ wgsl:3:22
  │
3 │             let p = &v[0];
  │                      ^^^^ invalid operand for address-of

"#,
    );

    check(
        "fn foo() {
            var v: vec2<f32>;
            let p = &v.x;
        }",
        r#"error: cannot take the address of a vector component
  ┌─ wgsl:3:22
  │
3 │             let p = &v.x;
  │                      ^^^ invalid operand for address-of

"#,
    );

    check(
        "fn foo() {
            var m: mat2x2<f32>;
            let p = &m[0][0];
        }",
        r#"error: cannot take the address of a vector component
  ┌─ wgsl:3:22
  │
3 │             let p = &m[0][0];
  │                      ^^^^^^^ invalid operand for address-of

"#,
    );
}

#[test]
fn vector_logical_ops() {
    // Const context
    check(
        "const and = vec2(true, false) && vec2(false, false);",
        r###"error: Cannot apply the binary op to the arguments
  ┌─ wgsl:1:13
  │
1 │ const and = vec2(true, false) && vec2(false, false);
  │             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ see msg

"###,
    );

    check(
        "const or = vec2(true, false) || vec2(false, false);",
        r###"error: Cannot apply the binary op to the arguments
  ┌─ wgsl:1:12
  │
1 │ const or = vec2(true, false) || vec2(false, false);
  │            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ see msg

"###,
    );

    // Runtime context
    check(
        "fn foo(a: vec2<bool>, b: vec2<bool>) {
            let y = a && b;
        }",
        r#"error: Incompatible operands: LogicalAnd(vec2<bool>, _)

"#,
    );

    check(
        "fn foo(a: vec2<bool>, b: vec2<bool>) {
            let y = a || b;
        }",
        r#"error: Incompatible operands: LogicalOr(vec2<bool>, _)

"#,
    );
}

#[test]
fn issue7165() {
    // Regression test for https://github.com/gfx-rs/wgpu/issues/7165
    // Any shader that parses but fails validation with a span will do.
    let shader = "
        struct Atom { a: atomic<u32> }
        fn non_constructible_return_type(a: Atom) -> Atom { return a; }
    ";

    // We need the span for the error, so have to invoke manually.
    let module = naga::front::wgsl::parse_str(shader).unwrap();
    let err = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .unwrap_err();

    // This is a proxy for doing the following (with an error
    // handler installed so it doesn't immediately panic):
    //
    // ```
    // device.create_shader_module(wgpu::ShaderModuleDescriptor {
    //     label,
    //     source: wgpu::ShaderSource::Naga(module),
    // });
    // ```
    //
    // `ShaderSource::Naga` causes the implementation to proceed with an empty
    // module source, which (prior to the fix for #7165) could panic when
    // rendering an error if the module contained spans.
    let _location = err.location("");
}

#[test]
fn wrong_argument_count() {
    check(
        "fn foo() -> f32 {
            return sin();
        }",
        r#"error: wrong number of arguments: expected 1, found 0
  ┌─ wgsl:2:20
  │
2 │             return sin();
  │                    ^^^ wrong number of arguments

"#,
    );
}

#[test]
fn too_many_arguments() {
    check(
        "fn foo() -> f32 {
            return sin(1.0, 2.0);
        }",
        r#"error: too many arguments passed to `sin`
  ┌─ wgsl:2:20
  │
2 │             return sin(1.0, 2.0);
  │                    ^^^      ^^^ unexpected argument #2
  │
  = note: The `sin` function accepts at most 1 argument(s)

"#,
    );
}

#[test]
fn too_many_arguments_2() {
    check(
        "fn foo() -> f32 {
            return distance(vec2<f32>(), 0i);
        }",
        r#"error: wrong type passed as argument #2 to `distance`
  ┌─ wgsl:2:20
  │
2 │             return distance(vec2<f32>(), 0i);
  │                    ^^^^^^^^              ^^ argument #2 has type `i32`
  │
  = note: `distance` accepts the following types for argument #2:
  = note: allowed type: f32
  = note: allowed type: f16
  = note: allowed type: f64
  = note: allowed type: vec2<f32>
  = note: allowed type: vec2<f16>
  = note: allowed type: vec2<f64>
  = note: allowed type: vec3<f32>
  = note: allowed type: vec3<f16>
  = note: allowed type: vec3<f64>
  = note: allowed type: vec4<f32>
  = note: allowed type: vec4<f16>
  = note: allowed type: vec4<f64>

"#,
    );
}

#[test]
fn inconsistent_type() {
    check(
        "fn foo() -> f32 {
            return dot(vec4<f32>(), vec3<f32>());
        }",
        "error: inconsistent type passed as argument #2 to `dot`
  ┌─ wgsl:2:20
  │
2 │             return dot(vec4<f32>(), vec3<f32>());
  │                    ^^^ ^^^^^^^^^^^  ^^^^^^^^^^^ argument #2 has type vec3<f32>
  │                        │\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20
  │                        this argument has type vec4<f32>, which constrains subsequent arguments
  │
  = note: Because argument #1 has type vec4<f32>, only the following types
  = note: (or types that automatically convert to them) are accepted for argument #2:
  = note: allowed type: vec4<f32>

",
    );
}

#[test]
fn more_inconsistent_type() {
    #[track_caller]
    fn variant(call: &str) {
        check_error_matches(
            &format!("fn f() {{ var x = {call}; }}"),
            "inconsistent type",
        );
    }

    variant("min(1.0, 1i)");
    variant("min(1i, 1.0)");
    variant("min(1i, 1f)");
    variant("min(1f, 1i)");

    variant("clamp(1, 1.0, 1i)");
    variant("clamp(1, 1i, 1.0)");
    variant("clamp(1, 1i, 1f)");
    variant("clamp(1, 1f, 1i)");
    variant("clamp(1.0, 1, 1i)");
    variant("clamp(1.0, 1.0, 1i)");
    variant("clamp(1.0, 1i, 1)");
    variant("clamp(1.0, 1i, 1.0)");
    variant("clamp(1.0, 1i, 1i)");
    variant("clamp(1.0, 1i, 1f)");
    variant("clamp(1.0, 1f, 1i)");
    variant("clamp(1i, 1, 1.0)");
    variant("clamp(1i, 1, 1f)");
    variant("clamp(1i, 1.0, 1)");
    variant("clamp(1i, 1.0, 1.0)");
    variant("clamp(1i, 1.0, 1i)");
    variant("clamp(1i, 1.0, 1f)");
    variant("clamp(1i, 1i, 1.0)");
    variant("clamp(1i, 1i, 1f)");
    variant("clamp(1i, 1f, 1)");
    variant("clamp(1i, 1f, 1.0)");
    variant("clamp(1i, 1f, 1i)");
    variant("clamp(1i, 1f, 1f)");
    variant("clamp(1f, 1, 1i)");
    variant("clamp(1f, 1.0, 1i)");
    variant("clamp(1f, 1i, 1)");
    variant("clamp(1f, 1i, 1.0)");
    variant("clamp(1f, 1i, 1i)");
    variant("clamp(1f, 1i, 1f)");
    variant("clamp(1f, 1f, 1i)");
}

/// Naga should not crash just because the type of a
/// bad argument is a struct.
#[test]
fn struct_names_in_argument_errors() {
    #[track_caller]
    fn variant(argument: &str) -> Result<naga::Module, naga::front::wgsl::ParseError> {
        let input = format!(
            r#"
                struct A {{ x: i32, }};
                fn f() {{ _ = sin({argument}); }}
            "#
        );
        naga::front::wgsl::parse_str(&input)
    }

    assert!(variant("1.0").is_ok());
    assert!(variant("1").is_ok());
    assert!(variant("1i").is_err());
    assert!(variant("A()").is_err());
}

/// Naga should not crash just because the type of a
/// bad conversion operand is a struct.
#[test]
fn struct_names_in_conversion_errors() {
    #[track_caller]
    fn variant(argument: &str) -> Result<naga::Module, naga::front::wgsl::ParseError> {
        let input = format!(
            r#"
                struct A {{ x: i32, }};
                fn f() {{ _ = i32({argument}); }}
            "#
        );
        naga::front::wgsl::parse_str(&input)
    }

    assert!(variant("1.0").is_ok());
    assert!(variant("1").is_ok());
    assert!(variant("1i").is_ok());
    assert!(variant("A()").is_err());
}

/// Naga should not crash just because the type of a
/// bad initializer is a struct.
#[test]
fn struct_names_in_init_errors() {
    #[track_caller]
    fn variant(init: &str) -> Result<naga::Module, naga::front::wgsl::ParseError> {
        let input = format!(
            r#"
                struct A {{ x: i32, }};
                fn f() {{ var y: i32 = {init}; }}
            "#
        );
        naga::front::wgsl::parse_str(&input)
    }

    assert!(variant("1").is_ok());
    assert!(variant("1i").is_ok());
    assert!(variant("1.0").is_err());
    assert!(variant("A()").is_err());
}

/// Constant evaluation with interesting values.
#[test]
fn const_eval_value_errors() {
    #[track_caller]
    fn variant(expr: &str) -> Result<naga::Module, naga::front::wgsl::ParseError> {
        let input = format!(
            r#"
                fn f() {{ _ = {expr}; }}
            "#
        );
        naga::front::wgsl::parse_str(&input)
    }

    assert!(variant("1/1").is_ok());
    assert!(variant("1/0").is_err());

    assert!(variant("f32(abs(1))").is_ok());
    assert!(variant("f32(abs(-9223372036854775807))").is_ok());
    assert!(variant("f32(abs(-9223372036854775807 - 1))").is_ok());
}

/// Constant evaluation of conversions from `f64`, `i64` and `u64`.
///
/// <https://github.com/gfx-rs/wgpu/issues/10931>
#[test]
fn const_eval_cast_from_64_bit() {
    no_validation_error(
        "
        enable wgpu_int16;
        enable wgpu_int64;
        enable wgpu_f64;

        const_assert i16(-1li) == i16(-1);
        const_assert i16(0x10002lu) == i16(2);
        const_assert i16(-1.5lf) == i16(-1);
        const_assert i16(1e10lf) == i16(32767);
        const_assert u16(0x10002li) == u16(2);
        const_assert u16(1.5lf) == u16(1);
        const_assert u16(-1.0lf) == u16(0);

        const_assert i32(1li) == 1i;
        const_assert i32(0x100000002li) == 2i;
        const_assert i32(0x1ffffffffli) == -1i;
        const_assert i32(-1.5lf) == -1i;
        const_assert i32(1e20lf) == 2147483647i;
        const_assert i32(-1e20lf) == -2147483647i - 1i;
        const_assert u32(-1li) == 0xffffffffu;
        const_assert u32(0x100000002lu) == 2u;
        const_assert u32(1.5lf) == 1u;
        const_assert u32(-1.0lf) == 0u;
        const_assert u32(1e20lf) == 0xffffffffu;

        const_assert f32(1.0lf) == 1.0f;
        const_assert f32(-0.5lf) == -0.5f;
        const_assert f32(1li) == 1.0f;
        const_assert f32(-3li) == -3.0f;
        const_assert f32(1lu) == 1.0f;

        const_assert f64(1lu) == 1.0lf;
        const_assert f64(-2li) == -2.0lf;
        const_assert f64(0x8000000000000000lu) == 9223372036854775808.0lf;

        const_assert bool(2li);
        const_assert !bool(0li);
        const_assert bool(2lu);
        const_assert !bool(0lu);
        const_assert bool(0.5lf);
        const_assert !bool(0.0lf);

        const_assert all(vec2<i32>(vec2(-1li, 3li)) == vec2(-1i, 3i));
        const_assert all(vec2<f32>(vec2(0.5lf, 2.0lf)) == vec2(0.5f, 2.0f));
        ",
        Capabilities::SHADER_INT16 | Capabilities::SHADER_INT64 | Capabilities::FLOAT64,
    );

    check_error_matches(
        "enable wgpu_f64; const a = f32(1e300lf);",
        "Float literal is infinite",
    );
}

/// Constant evaluation of `extractBits`.
///
/// <https://www.w3.org/TR/WGSL/#extractBits-signed-builtin>
#[test]
fn const_eval_extract_bits() {
    check_success(
        "
        // Unsigned: the bits above the field are zero.
        const_assert extractBits(0x12345678u, 8u, 8u) == 0x56u;
        const_assert extractBits(0xf0000000u, 28u, 4u) == 0xfu;
        const_assert extractBits(0x80000000u, 31u, 1u) == 1u;

        // Signed: the bits above the field copy the top bit of the field.
        const_assert extractBits(0x12345678i, 8u, 8u) == 0x56i;
        const_assert extractBits(8i, 3u, 1u) == -1i;
        const_assert extractBits(0x70000000i, 28u, 4u) == 7i;

        // A `count` of zero yields zero, and covering the full width is the identity.
        const_assert extractBits(0xffffffffu, 0u, 0u) == 0u;
        const_assert extractBits(0xffffffffu, 32u, 0u) == 0u;
        const_assert extractBits(0x12345678u, 0u, 32u) == 0x12345678u;
        const_assert extractBits(-1i, 0u, 32u) == -1i;

        // Component-wise on vectors.
        const_assert all(extractBits(vec2(0x12345678u, 0xf0f0f0f0u), 4u, 8u) == vec2(0x67u, 0xfu));
        const_assert all(extractBits(vec3(8i, 0i, -1i), 3u, 1u) == vec3(-1i, 0i, -1i));
        ",
    );
}

/// Constant evaluation of `insertBits`.
///
/// <https://www.w3.org/TR/WGSL/#insertBits-builtin>
#[test]
fn const_eval_insert_bits() {
    check_success(
        "
        // Only bits `offset..offset + count` change, and only the low `count`
        // bits of `newbits` are read.
        const_assert insertBits(0x12345678u, 0xffu, 8u, 8u) == 0x1234ff78u;
        const_assert insertBits(0x12345678u, 0xabcdu, 8u, 8u) == 0x1234cd78u;
        const_assert insertBits(0u, 1u, 31u, 1u) == 0x80000000u;
        const_assert insertBits(0i, -1i, 31u, 1u) == -2147483647i - 1i;
        const_assert insertBits(-1i, 0i, 0u, 31u) == -2147483647i - 1i;

        // A `count` of zero leaves `e` untouched, and covering the full width
        // replaces it entirely.
        const_assert insertBits(0x12345678u, 0xffffffffu, 0u, 0u) == 0x12345678u;
        const_assert insertBits(0x12345678u, 0xffffffffu, 32u, 0u) == 0x12345678u;
        const_assert insertBits(0x12345678u, 0xdeadbeefu, 0u, 32u) == 0xdeadbeefu;

        // Component-wise on vectors.
        const_assert all(insertBits(vec2(0u, 0u), vec2(0xfu, 0x3u), 4u, 4u) == vec2(0xf0u, 0x30u));
        ",
    );
}

/// Constant evaluation of `faceForward`, `reflect` and `refract`.
///
/// The values below are chosen so that every `f32` result doesn't round.
#[test]
fn const_eval_geometry() {
    check_success(
        "
        // faceForward returns `e1` when `dot(e2, e3)` is negative and `-e1`
        // otherwise, including when the dot product is exactly zero.
        const_assert all(faceForward(vec2(1.0, 2.0), vec2(-1.0, 0.0), vec2(1.0, 0.0)) == vec2(1.0, 2.0));
        const_assert all(faceForward(vec2(1.0, 2.0), vec2(1.0, 0.0), vec2(1.0, 0.0)) == vec2(-1.0, -2.0));
        const_assert all(faceForward(vec2(1.0, 2.0), vec2(0.0, 1.0), vec2(1.0, 0.0)) == vec2(-1.0, -2.0));
        const_assert all(faceForward(vec3(1.0, 2.0, 3.0), vec3(-1.0, 0.0, 0.0), vec3(1.0, 0.0, 0.0)) == vec3(1.0, 2.0, 3.0));

        // reflect is `e1 - 2 * dot(e2, e1) * e2`. A surface parallel to the
        // incident vector leaves it alone.
        const_assert all(reflect(vec2(1.0, -1.0), vec2(0.0, 1.0)) == vec2(1.0, 1.0));
        const_assert all(reflect(vec2(1.0, 0.0), vec2(1.0, 0.0)) == vec2(-1.0, 0.0));
        const_assert all(reflect(vec2(1.0, 0.0), vec2(0.0, 1.0)) == vec2(1.0, 0.0));
        const_assert all(reflect(vec3(1.0, -1.0, 0.0), vec3(0.0, 1.0, 0.0)) == vec3(1.0, 1.0, 0.0));

        // refract transmits the vector when `k` is non-negative.
        const_assert all(refract(vec2(0.0, -1.0), vec2(0.0, 1.0), 1.0) == vec2(0.0, -1.0));
        const_assert all(refract(vec2(0.5, -0.5), vec2(0.0, 1.0), 1.0) == vec2(0.5, -0.5));
        const_assert all(refract(vec2(0.5, -0.5), vec2(0.0, -1.0), 1.0) == vec2(0.5, 0.5));
        const_assert all(refract(vec2(0.0, -1.0), vec2(0.0, 1.0), 0.5) == vec2(0.0, -1.0));

        // Under total internal reflection it returns the zero vector instead.
        const_assert all(refract(vec2(0.8, -0.6), vec2(0.0, 1.0), 2.0) == vec2(0.0, 0.0));
        const_assert all(refract(vec3(0.8, -0.6, 0.0), vec3(0.0, 1.0, 0.0), 2.0) == vec3(0.0, 0.0, 0.0));
        ",
    );
}

/// A dot product that overflows will cause a shader creation error.
/// No resulting to infinity.
#[test]
fn const_eval_geometry_overflow() {
    for expr in [
        "faceForward(vec2(1.0, 0.0), vec2(3.4e38, 0.0), vec2(3.4e38, 0.0))",
        "reflect(vec2(1.0, 0.0), vec2(3.4e38, 0.0))",
        "refract(vec2(1.0, 0.0), vec2(3.4e38, 0.0), 1.0)",
    ] {
        let input = format!("const x = {expr};");
        let result = naga::front::wgsl::parse_str(&input);
        assert!(
            result.is_err(),
            "expected `{expr}` to overflow, got {result:#?}"
        );
    }
}

/// offset + count  past the width of the operand is an error w shader creation
/// when both are const expressions.
#[test]
fn bitfield_range_too_large() {
    check_error_matches(
        "const x = extractBits(0u, 30u, 8u);",
        "`offset` + `count` must be at most 32",
    );
    check_error_matches(
        "const x = extractBits(0u, 33u, 0u);",
        "`offset` + `count` must be at most 32",
    );
    check_error_matches(
        "const x = insertBits(0i, 0i, 1u, 32u);",
        "`offset` + `count` must be at most 32",
    );
    check_error_matches(
        "const x = insertBits(vec2(0u), vec2(0u), 4294967295u, 4294967295u);",
        "`offset` + `count` must be at most 32",
    );
}

/// Same as above
/// offset + count  past the width of the operand is an error w shader creation
/// when both are const expressions.
/// Even if the operand is not.
///
/// <https://github.com/gfx-rs/wgpu/issues/9152>
#[test]
fn bitfield_range_too_large_partially_const() {
    // The operand is a function parameter, so these calls never reach constant
    // evaluation at all.
    check_error_matches(
        "fn f(e: u32) -> u32 { return extractBits(e, 30u, 8u); }",
        "`offset` + `count` must be at most 32",
    );
    check_error_matches(
        "fn f(e: i32) -> i32 { return extractBits(e, 30u, 8u); }",
        "`offset` + `count` must be at most 32",
    );
    check_error_matches(
        "fn f(e: vec2<u32>) -> vec2<u32> { return extractBits(e, 30u, 8u); }",
        "`offset` + `count` must be at most 32",
    );
    check_error_matches(
        "fn f(e: u32, n: u32) -> u32 { return insertBits(e, n, 30u, 8u); }",
        "`offset` + `count` must be at most 32",
    );

    // `offset` and `count` are const expressions here too, just not literals.
    check_error_matches(
        "const OFFSET = 30u;
         fn f(e: u32) -> u32 { return extractBits(e, OFFSET, 8u); }",
        "`offset` + `count` must be at most 32",
    );

    // In range, so these are all fine.
    check_success("fn f(e: u32) -> u32 { return extractBits(e, 8u, 8u); }");
    check_success("fn f(e: u32) -> u32 { return extractBits(e, 0u, 32u); }");
    check_success("fn f(e: u32) -> u32 { return extractBits(e, 32u, 0u); }");
    check_success("fn f(e: u32, n: u32) -> u32 { return insertBits(e, n, 24u, 8u); }");

    // Nothing to check when `offset` and `count` are not const expressions.
    check_success("fn f(e: u32, o: u32, c: u32) -> u32 { return extractBits(e, o, c); }");

    // An out-of-range override expression is a pipeline creation error.
    check_success(
        "override o: u32;
         fn f(e: u32) -> u32 { return extractBits(e, o, 40u); }",
    );
}

#[test]
fn subgroup_capability() {
    // Some of these tests should be `check_extension_validation` tests that
    // also check handling of the enable directive, but that handling is not
    // currently correct. https://github.com/gfx-rs/wgpu/issues/8202

    // Non-barrier subgroup operations...

    // ...in fragment and compute shaders require [`Capabilities::SUBGROUP`]`.
    for stage in [naga::ShaderStage::Fragment, naga::ShaderStage::Compute] {
        let stage_attr = match stage {
            naga::ShaderStage::Fragment => "@fragment",
            naga::ShaderStage::Compute => "@compute @workgroup_size(1)",
            _ => unreachable!(),
        };
        check_one_validation! {
            &format!("
                {stage_attr}
                fn main() {{
                    _ = subgroupBallot(true);
                }}
            "),
            Err(naga::valid::ValidationError::EntryPoint {
                stage: err_stage,
                source: naga::valid::EntryPointError::Function(
                    naga::valid::FunctionError::MissingCapability(Capabilities::SUBGROUP)
                ),
                ..
            }) if *err_stage == stage
        }
    }

    // ...in fragment and compute shaders require *only* [`Capabilities::SUBGROUP`]`.
    for stage in [naga::ShaderStage::Fragment, naga::ShaderStage::Compute] {
        let stage_attr = match stage {
            naga::ShaderStage::Fragment => "@fragment",
            naga::ShaderStage::Compute => "@compute @workgroup_size(1)",
            _ => unreachable!(),
        };
        no_validation_error(
            &format!(
                "
                {stage_attr}
                fn main() {{
                    _ = subgroupBallot(true);
                }}
            "
            ),
            Capabilities::SUBGROUP,
        );
    }

    // ...in vertex shaders require both [`Capabilities::SUBGROUP`] and
    // [`Capabilities::SUBGROUP_VERTEX_STAGE`]`. (But note that
    // `create_validator` automatically sets `Capabilities::SUBGROUP` whenever
    // `Features::SUBGROUP_VERTEX` is available.)
    for cap in [Capabilities::SUBGROUP, Capabilities::SUBGROUP_VERTEX_STAGE] {
        check_validation! {
            "
                @vertex
                fn main() -> @builtin(position) vec4<f32> {{
                    _ = subgroupBallot(true);
                    return vec4();
                }}
            ":
            Err(_),
            cap
        }
    }
    no_validation_error(
        "
            @vertex
            fn main() -> @builtin(position) vec4<f32> {{
                _ = subgroupBallot(true);
                return vec4();
            }}
        ",
        Capabilities::SUBGROUP | Capabilities::SUBGROUP_VERTEX_STAGE,
    );

    // Subgroup barriers...

    // ...require both SUBGROUP and SUBGROUP_BARRIER.
    for cap in [Capabilities::SUBGROUP, Capabilities::SUBGROUP_BARRIER] {
        check_validation! {
            r#"
                @compute @workgroup_size(1)
                fn main() {
                    subgroupBarrier();
                }
            "#:
            Err(naga::valid::ValidationError::EntryPoint {
                stage: naga::ShaderStage::Compute,
                source: naga::valid::EntryPointError::Function(
                    naga::valid::FunctionError::MissingCapability(required_caps)
                ),
                ..
            }) if *required_caps == Capabilities::SUBGROUP | Capabilities::SUBGROUP_BARRIER,
            cap
        }
    }

    // ...are never supported in vertex shaders.
    check_validation! {
        r#"
            @vertex
            fn main() -> @builtin(position) vec4<f32> {
                subgroupBarrier();
                return vec4();
            }
        "#:
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Vertex,
            source: naga::valid::EntryPointError::ForbiddenStageOperations,
            ..
        }),
        Capabilities::SUBGROUP | Capabilities::SUBGROUP_BARRIER | Capabilities::SUBGROUP_VERTEX_STAGE
    }

    // ...are never supported in fragment shaders.
    check_validation! {
        r#"
            @fragment
            fn main() {
                subgroupBarrier();
            }
        "#:
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Fragment,
            source: naga::valid::EntryPointError::ForbiddenStageOperations,
            ..
        }),
        Capabilities::SUBGROUP | Capabilities::SUBGROUP_BARRIER
    }

    // The `subgroup_id` built-in...

    // ...in compute shaders requires [`Capabilities::SUBGROUP`]`.
    check_one_validation! {
        "
            @compute @workgroup_size(1)
            fn main(@builtin(subgroup_id) subgroup_id: u32) {{
            }}
        ",
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Compute,
            source: naga::valid::EntryPointError::Argument(
                _,
                naga::valid::VaryingError::UnsupportedCapability(Capabilities::SUBGROUP)
            ),
            ..
        })
    }

    // ...in compute shaders requires *only* [`Capabilities::SUBGROUP`]`.
    no_validation_error(
        "
        @compute @workgroup_size(1)
        fn main(@builtin(subgroup_id) subgroup_id: u32) {{
        }}
        ",
        Capabilities::SUBGROUP,
    );
}

#[test]
fn subgroup_ballot_requires_predicate() {
    check(
        "@compute @workgroup_size(1)
        fn main() {
            _ = subgroupBallot();
        }",
        r#"error: wrong number of arguments: expected 1, found 0
  ┌─ wgsl:3:17
  │
3 │             _ = subgroupBallot();
  │                 ^^^^^^^^^^^^^^ wrong number of arguments

"#,
    );
}

#[test]
fn subgroup_invalid_broadcast() {
    check_validation! {
        r#"
            fn main(id: u32) {
                _ = subgroupBroadcast(123, id);
            }
        "#:
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::InvalidSubgroup(
                naga::valid::SubgroupError::InvalidInvocationIdExprType(_),
            ),
            ..
        }),
        naga::valid::Capabilities::SUBGROUP
    }
    check_validation! {
        r#"
            fn main(id: u32) {
                _ = quadBroadcast(123, id);
            }
        "#:
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::InvalidSubgroup(
                naga::valid::SubgroupError::InvalidInvocationIdExprType(_),
            ),
            ..
        }),
        naga::valid::Capabilities::SUBGROUP
    }
}

#[test]
fn invalid_clip_distances() {
    // Missing capability or enable directive
    check_extension_validation! {
        Capabilities::CLIP_DISTANCES,
        r#"
            @vertex
            fn vs_main() -> @builtin(clip_distances) array<f32, 8> {
                var out: array<f32, 8>;
                return out;
            }
        "#,
        r###"error: the `clip_distances` enable extension is not enabled
  ┌─ wgsl:3:38
  │
3 │             fn vs_main() -> @builtin(clip_distances) array<f32, 8> {
  │                                      ^^^^^^^^^^^^^^ the `clip_distances` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable clip_distances;` at the top of the shader, before any other items.

"###,
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Vertex,
            source: naga::valid::EntryPointError::Result(
                naga::valid::VaryingError::UnsupportedCapability(Capabilities::CLIP_DISTANCES)
            ),
            ..
        })
    }

    // Maximum clip distances exceeded
    check_validation! {
        r#"
            enable clip_distances;
            struct VertexOutput {
                @builtin(position) pos: vec4f,
                @builtin(clip_distances) clip_distances: array<f32, 9>,
            }

            @vertex
            fn vs_main() -> VertexOutput {
                var out: VertexOutput;
                return out;
            }
        "#:
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Vertex,
            source: naga::valid::EntryPointError::Result(
                naga::valid::VaryingError::InvalidBuiltInType(naga::ir::BuiltIn::ClipDistances, _)
            ),
            ..
        }),
        naga::valid::Capabilities::CLIP_DISTANCES
    }
}

#[test]
fn recognized_but_unimplemented_enable_extension() {
    let extension = naga::front::wgsl::UnimplementedEnableExtension::Subgroups;
    // NOTE: We match exhaustively here to help maintainers add or remove variants to the above
    // array.
    let snapshot = match extension {
            naga::front::wgsl::UnimplementedEnableExtension::Subgroups => "\
error: the `subgroups` enable-extension is not yet supported
  ┌─ wgsl:1:8
  │
1 │ enable subgroups;
  │        ^^^^^^^^^ this enable-extension specifies standard functionality which is not yet implemented in Naga
  │
  = note: Let Naga maintainers know that you ran into this at <https://github.com/gfx-rs/wgpu/issues/5555>, so they can prioritize it!

",
        };

    let shader = {
        let extension = naga::front::wgsl::EnableExtension::Unimplemented(extension);
        format!("enable {};", extension.to_ident())
    };

    check(&shader, snapshot);
}

#[test]
fn max_type_size_large_array() {
    // The total size of an array is not resolved until validation. Type aliases
    // don't get spans so the error isn't very helpful.
    check_validation! {
        "alias LargeArray = array<u32, 1 << 29>;":
        Err(naga::valid::ValidationError::Layouter(
                naga::proc::LayoutError {
                    inner: naga::proc::LayoutErrorInner::TooLarge,
                    ..
                }
        ))
    }
}

#[test]
fn max_type_size_array_of_arrays() {
    // If the size of the base type of an array is oversize, the error is raised
    // during lowering. Anonymous types don't get spans so this error isn't very
    // helpful.
    check(
        "alias ArrayOfArrays = array<array<u32, 1 << 29>, 22>;",
        r#"error: type is too large
 = note: the maximum size is 2147483647 bytes

"#,
    );
}

#[test]
fn max_type_size_override_array() {
    // The validation that occurs after override processing should reject any
    // arrays that were overridden to be larger than the maximum size. Type
    // aliases don't get spans so the error isn't very helpful.
    let source = r#"
            override SIZE: u32 = 1;
            alias ArrayOfOverrideArrays = array<u32, SIZE>;

            var<workgroup> global: ArrayOfOverrideArrays;

            @compute @workgroup_size(64)
            fn main() {
                let used = &global;
            }
        "#;
    let module = naga::front::wgsl::parse_str(source).expect("module should parse");
    let info = valid::Validator::new(Default::default(), valid::Capabilities::all())
        .validate(&module)
        .expect("module should validate");

    let overrides = hashbrown::HashMap::from([(String::from("SIZE"), f64::from(1 << 29))]);
    let err = naga::back::pipeline_constants::process_overrides(&module, &info, None, &overrides)
        .unwrap_err();
    let naga::back::pipeline_constants::PipelineConstantError::ValidationError(err) = err else {
        panic!("expected a validation error, got {err:?}");
    };
    assert!(matches!(
        err.into_inner(),
        naga::valid::ValidationError::Layouter(naga::proc::LayoutError {
            inner: naga::proc::LayoutErrorInner::TooLarge,
            ..
        }),
    ));
}

#[test]
fn max_type_size_array_in_struct() {
    // If a struct member is oversize, the error is raised during lowering.
    // For struct members we can associate the error with the member.
    check(
        r#"
            struct ContainsLargeArray {
                arr: array<u32, 1 << 29>,
            }
        "#,
        r#"error: struct member is too large
  ┌─ wgsl:3:17
  │
3 │                 arr: array<u32, 1 << 29>,
  │                 ^^^ this member exceeds the maximum size
  │
  = note: the maximum size is 2147483647 bytes

"#,
    );
}

#[test]
fn max_type_size_two_arrays_in_struct() {
    // The total size of a struct is checked during lowering. For a struct,
    // we can associate the error with the struct itself.
    check(
        r#"
            struct TwoArrays {
                arr1: array<u32, 1 << 28>,
                arr2: array<u32, 1 << 28>,
            }
        "#,
        "error: type is too large
  ┌─ wgsl:2:13
  │\x20\x20
2 │ ╭             struct TwoArrays {
3 │ │                 arr1: array<u32, 1 << 28>,
4 │ │                 arr2: array<u32, 1 << 28>,
5 │ │             }
  │ ╰─────────────^ this type exceeds the maximum size
  │\x20\x20
  = note: the maximum size is 2147483647 bytes

",
    );
}

#[test]
fn max_type_size_array_of_structs() {
    // The total size of an array is not resolved until validation. Type aliases
    // don't get spans so the error isn't very helpful.
    check_validation! {
        r#"
            struct NotVeryBigStruct {
                data: u32,
            }
            alias BigArrayOfStructs = array<NotVeryBigStruct, 1 << 29>;
        "#:
        Err(naga::valid::ValidationError::Layouter(
                naga::proc::LayoutError {
                    inner: naga::proc::LayoutErrorInner::TooLarge,
                    ..
                }
        ))
    }
}

#[test]
fn max_type_size_array_constructor_with_oversize_type() {
    // An `array(...)` constructor expression invokes the layouter to compute
    // the stride of the constructed array. If a previously declared type is
    // oversize, the layouter encounters it and the error must be reported
    // rather than panicking.
    //
    // Regression test for <https://github.com/gfx-rs/wgpu/issues/9440>.
    check(
        r#"
            var<workgroup> big: array<u32, 1 << 29>;
            const A = array(1);
        "#,
        r#"error: type is too large
 = note: the maximum size is 2147483647 bytes

"#,
    );
}

#[test]
fn array_constructor_element_limit() {
    for (typed, len, success) in [
        (true, 2047, true),
        (false, 2047, true),
        (true, 2048, false),
        (false, 2048, false),
    ] {
        let ty = if typed {
            format!("<i32, {len}>")
        } else {
            String::new()
        };
        let input = format!(
            "fn f() {{ let a = array{ty}({}); }}",
            core::iter::repeat_n("0", len)
                .collect::<Vec<_>>()
                .join(", ")
        );
        if success {
            check_success(&input);
        } else {
            check_error_matches(&input, "maximum of 2047 elements");
        }
    }
}

#[test]
fn max_type_size_concretize_with_oversize_type() {
    // Concretizing an abstract array (here, indexing it with a non-constant
    // index forces concretization to a concrete element type) invokes the
    // layouter to compute the new array's stride. If a previously declared
    // type is oversize, the layouter encounters it and the error must be
    // reported rather than panicking.
    //
    // Regression test for <https://github.com/gfx-rs/wgpu/issues/9440>.
    check(
        r#"
            const a = array(0.);
            var<workgroup> big: array<u32, 1 << 29>;
            fn main(i: u32) {
                let x = a[i];
            }
        "#,
        r#"error: type is too large
 = note: the maximum size is 2147483647 bytes

"#,
    );
}

#[test]
fn source_with_control_char() {
    check(
        "\x07",
        "error: expected global item (`struct`, `const`, `var`, `alias`, `fn`, `diagnostic`, `enable`, `requires`, `;`) or the end of the file, found \"\\u{7}\"
  ┌─ wgsl:1:1
  │
1 │ �
  │ ^ expected global item (`struct`, `const`, `var`, `alias`, `fn`, `diagnostic`, `enable`, `requires`, `;`) or the end of the file

",
    );
}

#[test]
fn enumerant_with_template_parameters() {
    check(
        r#"var<private<xlerb, 1+2>> x: u32;"#,
        "error: unexpected template
  ┌─ wgsl:1:5
  │
1 │ var<private<xlerb, 1+2>> x: u32;
  │     ^^^^^^^^^^^^^^^^^^^ expected identifier

",
    );
}

/// Regression test: arguments to `rayQuery` builtins that are lowered to statements must be
/// covered by an `Emit` that comes *before* the statement. Previously,
/// `rayQueryGenerateIntersection` did not flush the pending `Emit` range, so an argument such as
/// `s.t` (an `AccessIndex` expression) was only emitted after the statement that used it.
#[test]
fn ray_query_statement_arguments_are_emitted_first() {
    check_validation! {
        r#"
            enable wgpu_ray_query;

            struct Candidate {
                t: f32,
            }

            fn generate(candidate: Candidate) {
                var rq: ray_query;
                while rayQueryProceed(&rq) {
                    rayQueryGenerateIntersection(&rq, candidate.t);
                }
            }
        "#:
        Ok(_),
        Capabilities::RAY_QUERY
    }
}

#[test]
fn ray_types_enable_extension() {
    check_extension_validation!(
        Capabilities::RAY_QUERY,
        r#"fn foo() {
            var a: ray_query;
        }
        "#,
        r#"error: the `wgpu_ray_query` enable extension is not enabled
  ┌─ wgsl:2:20
  │
2 │             var a: ray_query;
  │                    ^^^^^^^^^ the `wgpu_ray_query` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_ray_query;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::MissingCapability(Capabilities::RAY_QUERY),
            ..
        })
    );

    // can be enabled by either of these extensions
    check_extension_validation!(
        Capabilities::RAY_QUERY,
        r#"@group(0) @binding(0)
        var acc_struct: acceleration_structure;
        "#,
        r#"error: the `wgpu_ray_query` enable extension is not enabled
  ┌─ wgsl:2:25
  │
2 │         var acc_struct: acceleration_structure;
  │                         ^^^^^^^^^^^^^^^^^^^^^^ the `wgpu_ray_query` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_ray_query;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::MissingCapability(Capabilities::RAY_QUERY),
            ..
        }),
        Capabilities::RAY_TRACING_PIPELINE
    );
    check_extension_validation!(
        Capabilities::RAY_TRACING_PIPELINE,
        r#"@group(0) @binding(0)
        var acc_struct: acceleration_structure;
        "#,
        r#"error: the `wgpu_ray_query` enable extension is not enabled
  ┌─ wgsl:2:25
  │
2 │         var acc_struct: acceleration_structure;
  │                         ^^^^^^^^^^^^^^^^^^^^^^ the `wgpu_ray_query` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_ray_query;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::MissingCapability(Capabilities::RAY_QUERY),
            ..
        }),
        Capabilities::RAY_QUERY
    );
}

#[test]
fn ray_query_vertex_return_enable_extension() {
    check_extension_validation!(
        Capabilities::RAY_HIT_VERTEX_POSITION,
        r#"enable wgpu_ray_query;

        fn foo() {
            var a: ray_query<vertex_return>;
        }
        "#,
        r#"error: the `wgpu_ray_query_vertex_return` enable extension is not enabled
  ┌─ wgsl:4:30
  │
4 │             var a: ray_query<vertex_return>;
  │                              ^^^^^^^^^^^^^ the `wgpu_ray_query_vertex_return` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_ray_query_vertex_return;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::MissingCapability(
                Capabilities::RAY_HIT_VERTEX_POSITION
            ),
            ..
        })
    );

    check_extension_validation!(
        Capabilities::RAY_HIT_VERTEX_POSITION,
        r#"enable wgpu_ray_query;

        @group(0) @binding(0)
        var acc_struct: acceleration_structure<vertex_return>;
        "#,
        r#"error: the `wgpu_ray_query_vertex_return` enable extension is not enabled
  ┌─ wgsl:4:48
  │
4 │         var acc_struct: acceleration_structure<vertex_return>;
  │                                                ^^^^^^^^^^^^^ the `wgpu_ray_query_vertex_return` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_ray_query_vertex_return;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::MissingCapability(
                Capabilities::RAY_HIT_VERTEX_POSITION
            ),
            ..
        })
    );
}

#[test]
fn binding_array_enable_extension() {
    //buffers

    check_extension_validation!(
        Capabilities::BUFFER_BINDING_ARRAY,
        r#"struct UniformBuffer { data: u32 }
@group(0) @binding(0)
var<uniform> uniform_array: binding_array<UniformBuffer, 5>;"#,
        r#"error: the `wgpu_binding_array` enable extension is not enabled
  ┌─ wgsl:3:29
  │
3 │ var<uniform> uniform_array: binding_array<UniformBuffer, 5>;
  │                             ^^^^^^^^^^^^^ the `wgpu_binding_array` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_binding_array;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::BUFFER_BINDING_ARRAY
            ),
            ..
        })
    );

    check_extension_validation!(
        Capabilities::STORAGE_BUFFER_BINDING_ARRAY,
        r#"struct Buffer { data: u32 }
@group(0) @binding(0)
var<storage, read> storage_array: binding_array<Buffer, 5>;"#,
        r#"error: the `wgpu_binding_array` enable extension is not enabled
  ┌─ wgsl:3:35
  │
3 │ var<storage, read> storage_array: binding_array<Buffer, 5>;
  │                                   ^^^^^^^^^^^^^ the `wgpu_binding_array` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_binding_array;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::STORAGE_BUFFER_BINDING_ARRAY
            ),
            ..
        })
    );

    //textures and samplers
    check_extension_validation!(
        Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY,
        r#"@group(0) @binding(0)
        var texture_array_unbounded: binding_array<texture_2d<f32>>;"#,
        r#"error: the `wgpu_binding_array` enable extension is not enabled
  ┌─ wgsl:2:38
  │
2 │         var texture_array_unbounded: binding_array<texture_2d<f32>>;
  │                                      ^^^^^^^^^^^^^ the `wgpu_binding_array` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_binding_array;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY
            ),
            ..
        })
    );

    check_extension_validation!(
        Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY,
        r#"@group(0) @binding(0)
        var texture_array_bounded: binding_array<texture_2d<f32>, 5>;"#,
        r#"error: the `wgpu_binding_array` enable extension is not enabled
  ┌─ wgsl:2:36
  │
2 │         var texture_array_bounded: binding_array<texture_2d<f32>, 5>;
  │                                    ^^^^^^^^^^^^^ the `wgpu_binding_array` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_binding_array;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY
            ),
            ..
        })
    );

    check_extension_validation!(
        Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY,
        r#"@group(0) @binding(0)
        var texture_array_2darray: binding_array<texture_2d_array<f32>, 5>;"#,
        r#"error: the `wgpu_binding_array` enable extension is not enabled
  ┌─ wgsl:2:36
  │
2 │         var texture_array_2darray: binding_array<texture_2d_array<f32>, 5>;
  │                                    ^^^^^^^^^^^^^ the `wgpu_binding_array` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_binding_array;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY
            ),
            ..
        })
    );

    check_extension_validation!(
        Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY,
        r#"@group(0) @binding(0)
        var samp: binding_array<sampler, 5>;"#,
        r#"error: the `wgpu_binding_array` enable extension is not enabled
  ┌─ wgsl:2:19
  │
2 │         var samp: binding_array<sampler, 5>;
  │                   ^^^^^^^^^^^^^ the `wgpu_binding_array` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_binding_array;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY
            ),
            ..
        })
    );

    check_extension_validation!(
        Capabilities::STORAGE_TEXTURE_BINDING_ARRAY,
        r#"@group(0) @binding(0)
        var texture_array_storage: binding_array<texture_storage_2d<rgba32float, write>, 5>;"#,
        r#"error: the `wgpu_binding_array` enable extension is not enabled
  ┌─ wgsl:2:36
  │
2 │         var texture_array_storage: binding_array<texture_storage_2d<rgba32float, write>, 5>;
  │                                    ^^^^^^^^^^^^^ the `wgpu_binding_array` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_binding_array;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::STORAGE_TEXTURE_BINDING_ARRAY
            ),
            ..
        })
    );
}

#[test]
fn binding_array_requires_capability() {
    check_validation! {
        r#"
            enable wgpu_binding_array;
            struct Buffer { data: u32 }
            @group(0) @binding(0)
            var<storage> storage_array: binding_array<Buffer, 10>;
        "#:
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::STORAGE_BUFFER_BINDING_ARRAY
            ),
            ..
        })
    }

    check_validation! {
        r#"
            enable wgpu_binding_array;
            struct Buffer { data: u32 }
            @group(0) @binding(0)
            var<uniform> uniform_array: binding_array<Buffer, 10>;
        "#:
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::BUFFER_BINDING_ARRAY
            ),
            ..
        })
    }

    check_validation! {
        r#"
            enable wgpu_binding_array;
            @group(0) @binding(0)
            var storage_texture_array: binding_array<texture_storage_2d<rgba8unorm, write>, 10>;
        "#:
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::STORAGE_TEXTURE_BINDING_ARRAY
            ),
            ..
        })
    }

    check_validation! {
        r#"
            enable wgpu_binding_array;
            @group(0) @binding(0)
            var sampled_texture_array: binding_array<texture_2d<f32>, 10>;
        "#:
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY
            ),
            ..
        })
    }

    check_validation! {
        r#"
            enable wgpu_binding_array;
            @group(0) @binding(0)
            var sampler_array: binding_array<sampler, 10>;
        "#:
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY
            ),
            ..
        })
    }

    // Binding arrays of external textures are not yet supported.
    check_validation! {
        r#"
            enable wgpu_binding_array;
            @group(0) @binding(0)
            var external_texture_array: binding_array<texture_external, 10>;
        "#:
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::BindingArrayBaseExternalTextures,
            ..
        }),
        Capabilities::TEXTURE_EXTERNAL
    }

    // Binding arrays of acceleration structures require a capability.
    check_validation! {
        r#"
            enable wgpu_binding_array;
            enable wgpu_ray_query;
            @group(0) @binding(0)
            var acc_struct_array: binding_array<acceleration_structure, 10>;
        "#:
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::ACCELERATION_STRUCTURE_BINDING_ARRAY
            ),
            ..
        }),
        Capabilities::RAY_QUERY
    }
}

#[test]
fn cooperative_matrix_enable_extension() {
    for ty in [
        "coop_mat8x8",
        "coop_mat8x16",
        "coop_mat16x8",
        "coop_mat16x16",
    ] {
        let carets = "^".repeat(ty.len());

        check_extension_validation!(
            // Used in type declaration
            Capabilities::COOPERATIVE_MATRIX,
            &format!(
                r#"fn foo() {{
    var a: {ty}<f32, A>;
}}
"#
            ),
            &format!(
                r#"error: the `wgpu_cooperative_matrix` enable extension is not enabled
  ┌─ wgsl:2:12
  │
2 │     var a: {ty}<f32, A>;
  │            {carets} the `wgpu_cooperative_matrix` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_cooperative_matrix;` at the top of the shader, before any other items.

"#,
            ),
            Err(naga::valid::ValidationError::Type {
                source: naga::valid::TypeError::MissingCapability(Capabilities::COOPERATIVE_MATRIX),
                ..
            })
        );

        // Used as constructor
        check_extension_validation!(
            Capabilities::COOPERATIVE_MATRIX,
            &format!(
                r#"fn foo() {{
    let a = {ty}<f32, A>();
}}
"#,
            ),
            &format!(
                r#"error: the `wgpu_cooperative_matrix` enable extension is not enabled
  ┌─ wgsl:2:13
  │
2 │     let a = {ty}<f32, A>();
  │             {carets}^^^^^^^^ the `wgpu_cooperative_matrix` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_cooperative_matrix;` at the top of the shader, before any other items.

"#,
            ),
            Err(naga::valid::ValidationError::Type {
                source: naga::valid::TypeError::MissingCapability(Capabilities::COOPERATIVE_MATRIX),
                ..
            })
        );
    }
}

#[test]
fn cooperative_matrix_shape_mismatch() {
    // `A` is MxK, `B` is KxN and `C` is MxN, so each of these disagrees with
    // the others on exactly one of M, N or K.
    check_validation! {
        // K: A has 8 columns, B has 16 rows.
        "enable wgpu_cooperative_matrix;
         @compute @workgroup_size(32)
         fn main() {
             var a: coop_mat8x8<f32, A>;
             var b: coop_mat16x16<f32, B>;
             var c: coop_mat16x8<f32, C>;
             c = coopMultiplyAdd(a, b, c);
         }",
        // M: A has 8 rows, C has 16 rows.
        "enable wgpu_cooperative_matrix;
         @compute @workgroup_size(32)
         fn main() {
             var a: coop_mat16x8<f32, A>;
             var b: coop_mat16x16<f32, B>;
             var c: coop_mat16x16<f32, C>;
             c = coopMultiplyAdd(a, b, c);
         }",
        // N: B has 16 columns, C has 8 columns.
        "enable wgpu_cooperative_matrix;
         @compute @workgroup_size(32)
         fn main() {
             var a: coop_mat16x8<f32, A>;
             var b: coop_mat16x16<f32, B>;
             var c: coop_mat8x8<f32, C>;
             c = coopMultiplyAdd(a, b, c);
         }":
        Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::Function(
                naga::valid::FunctionError::Expression {
                    source: naga::valid::ExpressionError::InvalidCooperativeShapes { .. },
                    ..
                },
            ),
            ..
        }),
        naga::valid::Capabilities::COOPERATIVE_MATRIX
    }
}

#[test]
fn cooperative_matrix_component_type_mismatch() {
    check_validation! {
        "enable f16;
         enable wgpu_cooperative_matrix;
         @compute @workgroup_size(32)
         fn main() {
             var a: coop_mat8x8<f16, A>;
             var b: coop_mat8x8<f32, B>;
             var c: coop_mat8x8<f32, C>;
             c = coopMultiplyAdd(a, b, c);
         }":
        Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::Function(
                naga::valid::FunctionError::Expression {
                    source: naga::valid::ExpressionError::InvalidCooperativeComponentType { .. },
                    ..
                },
            ),
            ..
        }),
        naga::valid::Capabilities::COOPERATIVE_MATRIX | naga::valid::Capabilities::SHADER_FLOAT16
    }
}

#[test]
fn cooperative_matrix_mixed_accumulator_type() {
    // C may be a wider accumulator than A and B.
    no_validation_error(
        "enable f16;
         enable wgpu_cooperative_matrix;
         @compute @workgroup_size(32)
         fn main() {
             var a: coop_mat16x8<f16, A>;
             var b: coop_mat16x16<f16, B>;
             var c: coop_mat16x8<f32, C>;
             c = coopMultiplyAdd(a, b, c);
         }",
        naga::valid::Capabilities::COOPERATIVE_MATRIX | naga::valid::Capabilities::SHADER_FLOAT16,
    );
}

/// Tests for mesh shader extension validation via WGSL parsing.
///
/// Some mesh shader features can only be tested at parse-level in WGSL due to
/// parse-order limitations (e.g., mesh builtins in structs fail before mesh-specific
/// attributes are checked). For IR-level validation tests that directly test the
/// validator capability checks, see `validation::mesh_shader_capability`.
#[test]
fn mesh_shader_enable_extension() {
    // @task stage attribute
    check_extension_validation!(
        Capabilities::MESH_SHADER,
        r#"@task @workgroup_size(1)
        fn main() -> @builtin(mesh_task_size) vec3<u32> {
            return vec3(1u, 1u, 1u);
        }
        "#,
        r#"error: the `wgpu_mesh_shader` enable extension is not enabled
  ┌─ wgsl:1:2
  │
1 │ @task @workgroup_size(1)
  │  ^^^^ the `wgpu_mesh_shader` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_mesh_shader;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::UnsupportedCapability(Capabilities::MESH_SHADER),
            ..
        })
    );

    // @mesh stage attribute
    check_extension_validation!(
        Capabilities::MESH_SHADER,
        r#"struct MeshOutput { dummy: u32 }
        var<workgroup> mesh_output: MeshOutput;
        @mesh(mesh_output) @workgroup_size(1)
        fn main() {}
        "#,
        r#"error: the `wgpu_mesh_shader` enable extension is not enabled
  ┌─ wgsl:3:10
  │
3 │         @mesh(mesh_output) @workgroup_size(1)
  │          ^^^^ the `wgpu_mesh_shader` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_mesh_shader;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::UnsupportedCapability(Capabilities::MESH_SHADER),
            ..
        })
    );

    // @per_primitive attribute
    check_extension_validation!(
        Capabilities::MESH_SHADER,
        r#"struct FragInput {
            @location(0) @per_primitive value: f32,
        }
        @fragment
        fn main(input: FragInput) {}
        "#,
        r#"error: the `wgpu_mesh_shader` enable extension is not enabled
  ┌─ wgsl:2:27
  │
2 │             @location(0) @per_primitive value: f32,
  │                           ^^^^^^^^^^^^^ the `wgpu_mesh_shader` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_mesh_shader;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::Argument(
                _,
                naga::valid::VaryingError::UnsupportedCapability(Capabilities::MESH_SHADER)
            ),
            ..
        })
    );

    // `@payload`` attribute. It is not possible for this attribute to reach the validator
    // without the extension enabled, because the attribute is only allowed on mesh and task
    // stages, and those stages are rejected (with or without the `@payload` attribute) when
    // the mesh shader extension is not enabled.
    //
    // There is a direct-to-validator test case for `@payload` in `validation.rs`.
    check(
        r#"@compute @workgroup_size(1) @payload(foo)
        fn main() {}
        "#,
        r#"error: the `wgpu_mesh_shader` enable extension is not enabled
  ┌─ wgsl:1:30
  │
1 │ @compute @workgroup_size(1) @payload(foo)
  │                              ^^^^^^^ the `wgpu_mesh_shader` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_mesh_shader;` at the top of the shader, before any other items.

"#,
    );

    // `task_payload` address space
    check_extension_validation!(
        Capabilities::MESH_SHADER,
        r#"struct Payload { dummy: u32 }
        var<task_payload> taskPayload: Payload;
        @compute @workgroup_size(1)
        fn main() {
            taskPayload.dummy = 1u;
        }
        "#,
        r#"error: the `wgpu_mesh_shader` enable extension is not enabled
  ┌─ wgsl:2:13
  │
2 │         var<task_payload> taskPayload: Payload;
  │             ^^^^^^^^^^^^ the `wgpu_mesh_shader` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_mesh_shader;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::GlobalVariable {
            source: naga::valid::GlobalVariableError::UnsupportedCapability(
                Capabilities::MESH_SHADER
            ),
            ..
        })
    );
}

#[test]
fn per_vertex_enable_extension() {
    // `task_payload` address space
    check_extension_validation!(
        Capabilities::PER_VERTEX,
        r#"@fragment
fn fs_main(@location(0) @interpolate(per_vertex) v: array<f32, 3>) -> @location(0) vec4<f32> {
    return vec4(v[0], v[1], v[2], 1.0);
}

        "#,
        r#"error: the `wgpu_per_vertex` enable extension is not enabled
  ┌─ wgsl:2:38
  │
2 │ fn fs_main(@location(0) @interpolate(per_vertex) v: array<f32, 3>) -> @location(0) vec4<f32> {
  │                                      ^^^^^^^^^^ the `wgpu_per_vertex` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_per_vertex;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::Argument(
                0,
                naga::valid::VaryingError::UnsupportedCapability(
                    naga::valid::Capabilities::PER_VERTEX
                )
            ),
            ..
        })
    );
}

#[test]
fn debug_printf_enable_extension() {
    check_extension_validation!(
        Capabilities::DEBUG_PRINTF,
        r#"@compute @workgroup_size(1)
fn main() {
    debugPrintf("debug value: %d", 1i);
}

        "#,
        r#"error: the `wgpu_debug_printf` enable extension is not enabled
  ┌─ wgsl:3:5
  │
3 │     debugPrintf("debug value: %d", 1i);
  │     ^^^^^^^^^^^ the `wgpu_debug_printf` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_debug_printf;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::Function(
                naga::valid::FunctionError::MissingCapability(Capabilities::DEBUG_PRINTF)
            ),
            ..
        })
    );
}

#[test]
fn debug_printf_rejects_string_literal_outside_call() {
    check_error_matches(
        r#"enable wgpu_debug_printf;

@compute @workgroup_size(1)
fn main() {
    let _value = "not a debugPrintf format";
}
"#,
        "String literals are only supported in debugPrintf",
    );
}

#[test]
fn debug_printf_rejects_non_literal_format() {
    check_error_matches(
        r#"enable wgpu_debug_printf;

@compute @workgroup_size(1)
fn main() {
    debugPrintf(1i);
}
"#,
        "debugPrintf's first argument must be a string literal",
    );
}

#[test]
fn debug_printf_rejects_vector_argument() {
    check_validation! {
        r#"enable wgpu_debug_printf;

@compute @workgroup_size(1)
fn main() {
    debugPrintf("debug value: %v2f", vec2f(1.0, 2.0));
}
"#: Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::Function(
                naga::valid::FunctionError::InvalidDebugPrintfSpecifier(_)
            ),
            ..
        }),
        Capabilities::DEBUG_PRINTF
    }
}

#[test]
fn debug_printf_accepts_width_and_precision() {
    no_validation_error(
        r#"enable wgpu_debug_printf;

@compute @workgroup_size(1)
fn main() {
    debugPrintf("values: %8d %.2f %1.f %1.2f %%", 1i, 2.0f, 3.0f, 4.0f);
}
"#,
        Capabilities::DEBUG_PRINTF,
    );
}

#[test]
fn debug_printf_rejects_malformed_width_and_precision() {
    for specifier in ["%", "%2", "%2.", "%2.3", "%#x", "%1..f"] {
        check_one_validation!(
            &format!(
                "enable wgpu_debug_printf;
@compute @workgroup_size(1)
fn main() {{
    debugPrintf(\"{specifier}\");
}}"
            ),
            Err(naga::valid::ValidationError::EntryPoint {
                source: naga::valid::EntryPointError::Function(
                    naga::valid::FunctionError::InvalidDebugPrintfSpecifier(_)
                ),
                ..
            }),
            Capabilities::DEBUG_PRINTF
        );
    }
}

#[test]
fn debug_printf_rejects_wrong_specifier_type() {
    for (format, value, expected_actual) in [
        ("%f", "1u", "u32"),
        ("%.2g", "1u", "u32"),
        ("%d", "2.4f", "f32"),
        ("%lu", "1u", "u32"),
        ("%x", "vec2u(1)", "vec2<u32>"),
    ] {
        check_one_validation!(
            &format!(
                "enable wgpu_debug_printf;
@compute @workgroup_size(1)
fn main() {{
    debugPrintf(\"{format}\", {value});
}}"
            ),
            Err(naga::valid::ValidationError::EntryPoint {
                source: naga::valid::EntryPointError::Function(
                    naga::valid::FunctionError::InvalidDebugPrintfArgument {
                        specifier,
                        actual,
                        ..
                    }
                ),
                ..
            }) if specifier == &format[1..] && actual == expected_actual,
            Capabilities::DEBUG_PRINTF
        );
    }
}

/// Checks that every ray tracing pipeline binding in naga is invalid in other stages.
#[test]
fn check_ray_tracing_pipeline_bindings() {
    for (builtin, ty) in [
        ("ray_invocation_id", "vec3<u32>"),
        ("num_ray_invocations", "vec3<u32>"),
        ("instance_custom_data", "u32"),
        ("geometry_index", "u32"),
        ("world_ray_origin", "vec3<f32>"),
        ("world_ray_direction", "vec3<f32>"),
        ("object_ray_origin", "vec3<f32>"),
        ("object_ray_direction", "vec3<f32>"),
        ("ray_t_min", "f32"),
        ("ray_t_current_max", "f32"),
        ("object_to_world", "mat4x3<f32>"),
        ("world_to_object", "mat4x3<f32>"),
        ("hit_kind", "u32"),
        ("hit_barycentrics", "vec2<f32>"),
    ] {
        for stage in ["@compute @workgroup_size(1)", " @vertex", "@fragment"] {
            check_one_validation!(
                &format!(
                    "{stage}
            fn main(@builtin({builtin}) v: {ty}) {{}}
            "
                ),
                Err(naga::valid::ValidationError::EntryPoint {
                    source: naga::valid::EntryPointError::Argument(
                        0,
                        naga::valid::VaryingError::InvalidBuiltInStage(_),
                    ),
                    ..
                },)
            );
        }
    }
}

/// Checks that `hit_barycentrics` is rejected in the ray tracing pipeline stages
/// that have no hit, since it is backed by a hit attribute.
#[test]
fn check_ray_tracing_pipeline_hit_barycentrics_stage() {
    for stage in ["@ray_generation", "@miss @incoming_payload(incoming)"] {
        check_one_validation!(
            &format!(
                "enable wgpu_ray_tracing_pipeline;
            var<incoming_ray_payload> incoming: u32;

            {stage} fn main(@builtin(hit_barycentrics) bary: vec2<f32>) {{}}"
            ),
            Err(naga::valid::ValidationError::EntryPoint {
                source: naga::valid::EntryPointError::Argument(
                    0,
                    naga::valid::VaryingError::InvalidBuiltInStage(_),
                ),
                ..
            },),
            Capabilities::RAY_TRACING_PIPELINE
        );
    }
}

/// Checks ray generation stage is invalid without enable extension (other stages require `@incoming_payload` which forces a ray payload which is checked in [`check_ray_tracing_pipeline_payload`])
#[test]
fn check_ray_tracing_pipeline_ray_generation() {
    check_extension_validation!(
            Capabilities::RAY_TRACING_PIPELINE,
            "@ray_generation
                fn main() {{}}",
            "error: the `wgpu_ray_tracing_pipeline` enable extension is not enabled
  ┌─ wgsl:1:2
  │
1 │ @ray_generation
  │  ^^^^^^^^^^^^^^ the `wgpu_ray_tracing_pipeline` \"Enable Extension\" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_ray_tracing_pipeline;` at the top of the shader, before any other items.

",
            Err(naga::valid::ValidationError::EntryPoint {
                source: naga::valid::EntryPointError::UnsupportedCapability(naga::valid::Capabilities::RAY_TRACING_PIPELINE),
                ..
            },)
        );
}

#[test]
fn check_ray_tracing_pipeline_payload() {
    for space in ["ray_payload", "incoming_ray_payload"] {
        // ascii is a byte per char so length is fine
        let space_arrows = "^".to_string().repeat(space.len());
        check_extension_validation!(
            Capabilities::RAY_TRACING_PIPELINE,
            &format!("var<{space}> payload: u32;"),
            &format!("error: the `wgpu_ray_tracing_pipeline` enable extension is not enabled
  ┌─ wgsl:1:5
  │
1 │ var<{space}> payload: u32;
  │     {space_arrows} the `wgpu_ray_tracing_pipeline` \"Enable Extension\" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_ray_tracing_pipeline;` at the top of the shader, before any other items.

"),
            Err(naga::valid::ValidationError::GlobalVariable {
                source: naga::valid::GlobalVariableError::UnsupportedCapability(naga::valid::Capabilities::RAY_TRACING_PIPELINE),
                ..
            },)
        );
    }
}

#[test]
fn check_ray_tracing_pipeline_incoming_payload_required() {
    for stage in ["any_hit", "closest_hit", "miss"] {
        // ascii is a byte per char so length is fine
        let stage_arrows = "^".to_string().repeat(stage.len());
        check(
            &format!("enable wgpu_ray_tracing_pipeline; @{stage} fn main() {{}}"),
            &format!("error: incoming payload is missing on a `closest_hit`, `any_hit` or `miss` shader entry point
  ┌─ wgsl:1:36
  │
1 │ enable wgpu_ray_tracing_pipeline; @{stage} fn main() {{}}
  │                                    {stage_arrows} must be paired with a `@incoming_payload` attribute

"),
        );
    }
}

#[test]
fn check_ray_tracing_pipeline_payload_disallowed() {
    for (stage, output, stmt) in [
        (
            "var<incoming_ray_payload> incoming: u32; @any_hit @incoming_payload(incoming)",
            "",
            "",
        ),
        ("@compute @workgroup_size(1)", "", ""),
        (
            "@vertex",
            " -> @builtin(position) vec4<f32>",
            "return vec4();",
        ),
        ("@fragment", "", ""),
    ] {
        check_one_validation!(
            &format!(
                "enable wgpu_ray_tracing_pipeline;
            @group(0) @binding(0) var acc_struct: acceleration_structure;
            var<ray_payload> payload: u32;

            {stage} fn main() {output} {{_ = payload; {stmt}}}"
            ),
            Err(naga::valid::ValidationError::EntryPoint {
                source: naga::valid::EntryPointError::RayPayloadInInvalidStage(_),
                ..
            },),
            Capabilities::RAY_TRACING_PIPELINE
        );
    }
}

#[track_caller]
fn check_with_capabilities(input: &str, snapshot: &str, capabilities: Capabilities) {
    let mut options = naga::front::wgsl::Options::new();
    options.capabilities = capabilities;
    let mut frontend = naga::front::wgsl::Frontend::new_with_options(options);
    let output = match frontend.parse(input) {
        Ok(_) => panic!("expected parser error, but parsing succeeded!"),
        Err(err) => err.emit_to_string(input),
    };
    if output != snapshot {
        for diff in diff::lines(snapshot, &output) {
            match diff {
                diff::Result::Left(l) => println!("-{l}"),
                diff::Result::Both(l, _) => println!(" {l}"),
                diff::Result::Right(r) => println!("+{r}"),
            }
        }
        panic!("Error snapshot failed");
    }
}

#[test]
fn enable_without_capability() {
    for extension in ImplementedEnableExtension::all() {
        let ident = EnableExtension::from(*extension).to_ident();
        let carets = "^".repeat(ident.len());
        check_with_capabilities(
            &format!("enable {ident};"),
            &format!(
                "error: the `{ident}` extension is not supported in the current environment
  ┌─ wgsl:1:8
  │
1 │ enable {ident};
  │        {carets} unsupported enable-extension

"
            ),
            !extension.capability(),
        );
    }
}

#[test]
fn bitwise_shift_errors() {
    // 32-bit const by const >= bitwidth
    check_error_matches(
        "const N: u32 = 1u >> 32;",
        "RHS of shift operation is greater than or equal to 32",
    );
    check_error_matches(
        "const N: i32 = 1i >> 32;",
        "RHS of shift operation is greater than or equal to 32",
    );

    // 32-bit const by const overflow
    check_error_matches("const N: u32 = 0xFFFFFFFFu << 1;", "overflowed");
    check_error_matches("const N: i32 = 1i << 31;", "overflowed");

    // 32-bit const by const negative shift
    check_error_matches("const N: u32 = 1u << -1;", "cannot represent");
    check_error_matches("const N: i32 = 1i << -1;", "cannot represent");

    // 32-bit runtime by const < bitwidth
    check_success("fn foo() { var x: u32; var n = x << 31; }");
    check_success("fn foo() { var x: i32; var n = x << 31; }");
    check_success("fn foo() { var x: u32; var n = x >> 31; }");
    check_success("fn foo() { var x: i32; var n = x >> 31; }");

    // 32-bit runtime by const >= bitwidth
    check_validation! {
        "fn foo() { var x: u32; var n = x >> 32; }",
        "fn foo() { var x: i32; var n = x >> 32; }",
        "fn foo() { var x: u32; var n = x << 32; }",
        "fn foo() { var x: i32; var n = x << 32; }":
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::Expression {
                source: naga::valid::ExpressionError::ShiftAmountTooLarge { .. },
                ..
            },
            ..
        })
    }

    // (CTS has more 32-bit test cases)

    // Const evaluation of `i64` and `u64` is not implemented, https://github.com/gfx-rs/wgpu/issues/8972

    // 64-bit runtime by const < bitwidth
    check_success("enable wgpu_int64; fn foo() { var x: u64; var n = x << 63; }");
    check_success("enable wgpu_int64; fn foo() { var x: i64; var n = x << 63; }");
    check_success("enable wgpu_int64; fn foo() { var x: u64; var n = x >> 63; }");
    check_success("enable wgpu_int64; fn foo() { var x: i64; var n = x >> 63; }");

    // 64-bit runtime by const >= bitwidth
    check_validation! {
        "enable wgpu_int64; fn foo() { var x: u64; var n = x << 64; }",
        "enable wgpu_int64; fn foo() { var x: i64; var n = x << 64; }",
        "enable wgpu_int64; fn foo() { var x: u64; var n = x >> 64; }",
        "enable wgpu_int64; fn foo() { var x: i64; var n = x >> 64; }":
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::Expression {
                source: naga::valid::ExpressionError::ShiftAmountTooLarge { .. },
                ..
            },
            ..
        }),
        naga::valid::Capabilities::SHADER_INT64
    }
}

#[test]
fn unterminated_block_comment_errors() {
    check_success("/* Closed */");

    check_error_matches("/* unterminated", "unterminated block comment");
    check_error_matches(
        "/* unterminated /* terimated inner */",
        "unterminated block comment",
    );
    check_error_matches(
        "const N: u32 = 1u; /* Trailing unterminated",
        "unterminated block comment",
    )
}

#[test]
fn compute_shaders_dont_accept_result_types() {
    check_validation! {
        "
        @compute @workgroup_size(1)
        fn main() -> @location(0) u32 { return 0; }
        ":
        Err(
            naga::valid::ValidationError::EntryPoint {
                stage: naga::ShaderStage::Compute,
                source: naga::valid::EntryPointError::UnexpectedComputeShaderEntryResult,
                ..
            },
        )
    }

    check_validation! {
        "
        struct ComputeOutput {
            @location(0) output0: vec4<f32>,
            @location(1) output1: u32,
        }
        @compute @workgroup_size(1)
        fn main() -> ComputeOutput { return ComputeOutput(vec4(0.0), 1); }
        ":
        Err(
            naga::valid::ValidationError::EntryPoint {
                stage: naga::ShaderStage::Compute,
                source: naga::valid::EntryPointError::UnexpectedComputeShaderEntryResult,
                ..
            },
        )
    }
}

#[test]
fn user_locations_not_accepted_in_compute_entry_point_arguments() {
    check_validation! {
        "
        @compute @workgroup_size(1)
        fn main(@location(0) _input: u32) { return; }
        ":
        Err(
            naga::valid::ValidationError::EntryPoint {
                stage: naga::ShaderStage::Compute,
                source: naga::valid::EntryPointError::Argument(
                    0,
                    naga::valid::VaryingError::InvalidAttributeInStage(
                        "location",
                        naga::ShaderStage::Compute,
                    ),
                ),
                ..
            },
        )
    }

    check_validation! {
        "
        struct ComputeInput {
            @location(0) input0: vec4<f32>,
            @location(1) input1: u32,
        }
        @compute @workgroup_size(1)
        fn main(_input: ComputeInput) { return; }
        ":
        Err(
            naga::valid::ValidationError::EntryPoint {
                stage: naga::ShaderStage::Compute,
                source: naga::valid::EntryPointError::Argument(
                    0,
                    naga::valid::VaryingError::InvalidAttributeInStage(
                        "location",
                        naga::ShaderStage::Compute
                    ),
                ),
                ..
            },
        )
    }
}

#[test]
fn ray_query_store() {
    // ray queries cannot be stored to despite them being a `var`
    check_validation! {
        r#"
            enable wgpu_ray_query;

            @compute @workgroup_size(1)
            fn main() {
                var rq: ray_query;
                var rq_2: ray_query;
                rq = rq_2;
            }
        "#:
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Compute,
            source: naga::valid::EntryPointError::Function(
                naga::valid::FunctionError::RayQueryStore(_)
            ),
            ..
        }),
        Capabilities::RAY_QUERY
    }
}

#[test]
fn ray_query_initializer() {
    // ray queries cannot have initializers
    check_validation! {
        r#"
            enable wgpu_ray_query;

            @compute @workgroup_size(1)
            fn main() {
                var rq: ray_query = ray_query();
            }
        "#:
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::Compute,
            source: naga::valid::EntryPointError::Function(
                naga::valid::FunctionError::LocalVariable {
                    source: naga::valid::LocalVariableError::RayQueryWithInitializeExpression,
                    ..
                },
            ),
            ..
        }),
        Capabilities::RAY_QUERY
    }
}

#[test]
fn ray_query_let() {
    check_error_matches(
        "
            enable wgpu_ray_query;

            @compute @workgroup_size(1)
            fn main() {
                var rq: ray_query;
                let _rq_1 = rq;
            }
        ",
        "Ray query with initialize",
    );
}

#[test]
fn ray_query_as_binding() {
    // ray queries cannot be in bindings
    check_validation! {
        r#"
            enable wgpu_ray_query;

            @group(0) @binding(0)
            var rq: ray_query;

            @compute @workgroup_size(1)
            fn main() {
                _=rq;
            }
        "#:
        Err(naga::valid::ValidationError::GlobalVariable {  source: naga::valid::GlobalVariableError::InvalidBinding, ..}),
        Capabilities::RAY_QUERY
    }
}

/// The `hit_object` type requires the `wgpu_ray_tracing_invocation_reorder`
/// enable extension and the matching capability.
#[test]
fn check_ray_tracing_invocation_reorder_hit_object_type() {
    check_extension_validation!(
        Capabilities::RAY_TRACING_INVOCATION_REORDER,
        r#"fn f() {
    var ho: hit_object;
}
"#,
        r#"error: the `wgpu_ray_tracing_invocation_reorder` enable extension is not enabled
  ┌─ wgsl:2:13
  │
2 │     var ho: hit_object;
  │             ^^^^^^^^^^ the `wgpu_ray_tracing_invocation_reorder` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_ray_tracing_invocation_reorder;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::MissingCapability(
                Capabilities::RAY_TRACING_INVOCATION_REORDER
            ),
            ..
        })
    );
}

/// `reorderThread` requires the `wgpu_ray_tracing_invocation_reorder` enable
/// extension, even in the form that takes no hit object.
#[test]
fn check_ray_tracing_invocation_reorder_reorder_thread() {
    check_extension_validation!(
        Capabilities::RAY_TRACING_INVOCATION_REORDER,
        r#"enable wgpu_ray_tracing_pipeline;

@ray_generation
fn main() {
    reorderThread(1u, 2u);
}
"#,
        r#"error: the `wgpu_ray_tracing_invocation_reorder` enable extension is not enabled
  ┌─ wgsl:5:5
  │
5 │     reorderThread(1u, 2u);
  │     ^^^^^^^^^^^^^ the `wgpu_ray_tracing_invocation_reorder` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_ray_tracing_invocation_reorder;` at the top of the shader, before any other items.

"#,
        Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::Function(
                naga::valid::FunctionError::MissingCapability(
                    Capabilities::RAY_TRACING_INVOCATION_REORDER
                ),
            ),
            ..
        })
    );
}

/// Every hit object built-in is rejected without the enable extension, because
/// the `hit_object` type it operates on is itself gated by that extension.
#[test]
fn check_ray_tracing_invocation_reorder_builtins_need_extension() {
    for call in [
        "hitObjectTraceRay(&ho, acc_struct, desc, &payload)",
        "hitObjectRecordMiss(&ho, desc)",
        "hitObjectRecordEmpty(&ho)",
        "hitObjectExecuteShader(&ho, &payload)",
        "_ = hitObjectIsEmpty(&ho)",
        "_ = hitObjectIsHit(&ho)",
        "_ = hitObjectIsMiss(&ho)",
        "_ = hitObjectGetIntersection(&ho)",
        "hitObjectRecordFromQuery(&ho, &rq)",
        "reorderThread(&ho)",
        "reorderThread(&ho, 1u, 2u)",
    ] {
        check(
            &format!(
                r#"enable wgpu_ray_tracing_pipeline;
enable wgpu_ray_query;
@group(0) @binding(0) var acc_struct: acceleration_structure;
var<ray_payload> payload: u32;

@ray_generation
fn main() {{
    var ho: hit_object;
    var rq: ray_query;
    let desc = RayDesc(0u, 0xffu, 0.1, 100.0, vec3(0.0), vec3(0.0, 1.0, 0.0));
    {call};
}}
"#
            ),
            r#"error: the `wgpu_ray_tracing_invocation_reorder` enable extension is not enabled
  ┌─ wgsl:8:13
  │
8 │     var ho: hit_object;
  │             ^^^^^^^^^^ the `wgpu_ray_tracing_invocation_reorder` "Enable Extension" is needed for this functionality, but it is not currently enabled.
  │
  = note: You can enable this extension by adding `enable wgpu_ray_tracing_invocation_reorder;` at the top of the shader, before any other items.

"#,
        );
    }
}

/// `hitObjectRecordFromQuery` requires a pointer to a ray query, not to
/// anything else.
#[test]
fn check_ray_tracing_invocation_reorder_record_from_query_wrong_pointer() {
    check(
        "enable wgpu_ray_tracing_pipeline;
enable wgpu_ray_tracing_invocation_reorder;

@ray_generation
fn main() {
    var ho: hit_object;
    hitObjectRecordFromQuery(&ho, &ho);
}
",
        "error: ray query operation is done on a pointer to a non-ray-query
  ┌─ wgsl:7:35
  │
7 │     hitObjectRecordFromQuery(&ho, &ho);
  │                                   ^^^ ray query pointer is invalid

",
    );
}

/// Reordering by a hit object is only allowed in the ray generation stage.
#[test]
fn check_ray_tracing_invocation_reorder_hit_object_reorder_stage() {
    for call in ["reorderThread(&ho)", "reorderThread(&ho, 1u, 2u)"] {
        check_one_validation!(
            &format!(
                r#"
                    enable wgpu_ray_tracing_pipeline;
                    enable wgpu_ray_tracing_invocation_reorder;

                    var<incoming_ray_payload> incoming: u32;

                    @closest_hit @incoming_payload(incoming)
                    fn main() {{
                        var ho: hit_object;
                        {call};
                    }}
                "#
            ),
            Err(naga::valid::ValidationError::EntryPoint {
                source: naga::valid::EntryPointError::ForbiddenStageOperations,
                ..
            }),
            Capabilities::RAY_TRACING_PIPELINE | Capabilities::RAY_TRACING_INVOCATION_REORDER
        );
    }
}

/// Hit object variables cannot have initializers.
#[test]
fn check_ray_tracing_invocation_reorder_initializer() {
    check_validation! {
        r#"
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            @ray_generation
            fn main() {
                var ho: hit_object = hit_object();
            }
        "#:
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::RayGeneration,
            source: naga::valid::EntryPointError::Function(
                naga::valid::FunctionError::LocalVariable {
                    source: naga::valid::LocalVariableError::HitObjectWithInitializeExpression,
                    ..
                },
            ),
            ..
        }),
        Capabilities::RAY_TRACING_PIPELINE | Capabilities::RAY_TRACING_INVOCATION_REORDER
    }
}

/// `hit_object()` is not a value that can be constructed, even where the
/// result is discarded: the SPIR-V type has no null constant.
#[test]
fn check_ray_tracing_invocation_reorder_zero_value() {
    check_validation! {
        r#"
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            @ray_generation
            fn main() {
                _ = hit_object();
            }
        "#:
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::RayGeneration,
            source: naga::valid::EntryPointError::Function(
                naga::valid::FunctionError::Expression {
                    source: naga::valid::ExpressionError::InvalidZeroValue(_),
                    ..
                },
            ),
            ..
        }),
        Capabilities::RAY_TRACING_PIPELINE | Capabilities::RAY_TRACING_INVOCATION_REORDER
    }
}

/// Hit objects cannot be loaded, even though they are declared with `var`. This
/// also prevents copying one hit object to another.
#[test]
fn check_ray_tracing_invocation_reorder_load() {
    check_validation! {
        r#"
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            @ray_generation
            fn main() {
                var ho: hit_object;
                var ho_2: hit_object;
                ho = ho_2;
            }
        "#,
        r#"
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            @ray_generation
            fn main() {
                var ho: hit_object;
                _ = ho;
            }
        "#:
        Err(naga::valid::ValidationError::EntryPoint {
            stage: naga::ShaderStage::RayGeneration,
            source: naga::valid::EntryPointError::Function(
                naga::valid::FunctionError::Expression {
                    source: naga::valid::ExpressionError::InvalidPointerType(_),
                    ..
                },
            ),
            ..
        }),
        Capabilities::RAY_TRACING_PIPELINE | Capabilities::RAY_TRACING_INVOCATION_REORDER
    }
}

/// Functions cannot return hit objects.
#[test]
fn check_ray_tracing_invocation_reorder_return() {
    check_validation! {
        r#"
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            fn make() -> hit_object {
                var ho: hit_object;
                return ho;
            }

            @ray_generation
            fn main() {
                _ = make();
            }
        "#:
        Err(naga::valid::ValidationError::Function {
            source: naga::valid::FunctionError::NonConstructibleReturnType,
            ..
        }),
        Capabilities::RAY_TRACING_PIPELINE | Capabilities::RAY_TRACING_INVOCATION_REORDER
    }
}

/// Hit objects cannot be array elements or struct members, in any address
/// space or stage.
#[test]
fn check_ray_tracing_invocation_reorder_composite() {
    check_validation! {
        r#"
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            @ray_generation
            fn main() {
                var a: array<hit_object, 2>;
                _ = hitObjectIsHit(&a[0]);
            }
        "#,
        r#"
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            struct S {
                ho: hit_object,
            }

            @ray_generation
            fn main() {
                var s: S;
            }
        "#,
        r#"
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            var<private> a: array<hit_object, 2>;

            @ray_generation
            fn main() {}
        "#,
        r#"
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            struct S {
                ho: hit_object,
            }

            var<workgroup> s: S;

            @ray_generation
            fn main() {}
        "#,
        r#"
            enable wgpu_ray_tracing_invocation_reorder;

            @compute @workgroup_size(1)
            fn main() {
                let a = array<hit_object, 1>();
            }
        "#:
        Err(naga::valid::ValidationError::Type {
            source: naga::valid::TypeError::InvalidArrayBaseType(_)
                | naga::valid::TypeError::InvalidData(_),
            ..
        }),
        Capabilities::RAY_TRACING_PIPELINE | Capabilities::RAY_TRACING_INVOCATION_REORDER
    }
}

/// A `let` binding of a hit object is rejected, since a `let` requires an
/// initializer.
#[test]
fn check_ray_tracing_invocation_reorder_let() {
    check_error_matches(
        "
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            @ray_generation
            fn main() {
                var ho: hit_object;
                let _ho_1 = ho;
            }
        ",
        "Hit object with initialize",
    );
}

/// Merely declaring a hit object variable is only allowed in the ray tracing
/// pipeline stages that can hold a hit, whether the declaration is in the
/// entry point itself or in a function it calls. Otherwise a SPIR-V module for
/// an unrelated stage would demand the invocation reorder capability.
#[test]
fn check_ray_tracing_invocation_reorder_local_variable_stage() {
    for body in ["var ho: hit_object;", "declare();"] {
        check_one_validation!(
            &format!(
                r#"
                    enable wgpu_ray_tracing_invocation_reorder;

                    fn declare() {{
                        var ho: hit_object;
                    }}

                    @compute @workgroup_size(1)
                    fn main() {{
                        {body}
                    }}
                "#
            ),
            Err(naga::valid::ValidationError::EntryPoint {
                stage: naga::ShaderStage::Compute,
                source: naga::valid::EntryPointError::ForbiddenStageOperations,
                ..
            }),
            Capabilities::RAY_TRACING_INVOCATION_REORDER
        );
    }
}

/// `reorderThread` is only allowed in the ray generation stage.
#[test]
fn check_ray_tracing_invocation_reorder_reorder_thread_stage() {
    check_one_validation!(
        r#"
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            var<incoming_ray_payload> incoming: u32;

            @closest_hit @incoming_payload(incoming)
            fn main() {
                reorderThread(1u, 2u);
            }
        "#,
        Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::ForbiddenStageOperations,
            ..
        }),
        Capabilities::RAY_TRACING_PIPELINE | Capabilities::RAY_TRACING_INVOCATION_REORDER
    );
}

/// Hit object operations are only allowed in the ray tracing pipeline stages
/// that can have a hit.
#[test]
fn check_ray_tracing_invocation_reorder_hit_object_stage() {
    check_one_validation!(
        r#"
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            @group(0) @binding(0) var acc_struct: acceleration_structure;
            var<ray_payload> payload: u32;

            @compute @workgroup_size(1)
            fn main() {
                var ho: hit_object;
                let desc = RayDesc(0u, 0xffu, 0.1, 100.0, vec3(0.0), vec3(0.0, 1.0, 0.0));
                hitObjectTraceRay(&ho, acc_struct, desc, &payload);
            }
        "#,
        Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::ForbiddenStageOperations,
            ..
        }),
        Capabilities::RAY_TRACING_PIPELINE | Capabilities::RAY_TRACING_INVOCATION_REORDER
    );
}

/// All ray tracing pipeline payloads in a module must have the same type,
/// including the ones passed to hit object operations.
#[test]
fn check_ray_tracing_invocation_reorder_mismatched_payload() {
    check_one_validation!(
        r#"
            enable wgpu_ray_tracing_pipeline;
            enable wgpu_ray_tracing_invocation_reorder;

            @group(0) @binding(0) var acc_struct: acceleration_structure;
            var<ray_payload> payload: u32;
            var<ray_payload> other_payload: f32;

            @ray_generation
            fn main() {
                var ho: hit_object;
                let desc = RayDesc(0u, 0xffu, 0.1, 100.0, vec3(0.0), vec3(0.0, 1.0, 0.0));
                traceRay(acc_struct, desc, &payload);
                hitObjectExecuteShader(&ho, &other_payload);
            }
        "#,
        Err(naga::valid::ValidationError::EntryPoint {
            source: naga::valid::EntryPointError::Function(
                naga::valid::FunctionError::MismatchedPayloadType(_, _),
            ),
            ..
        }),
        Capabilities::RAY_TRACING_PIPELINE | Capabilities::RAY_TRACING_INVOCATION_REORDER
    );
}

/// The operands of `reorderThread` are `u32`, so anything that does not
/// automatically convert to `u32` is rejected.
#[test]
fn check_ray_tracing_invocation_reorder_non_u32_hint() {
    check(
        "enable wgpu_ray_tracing_pipeline;
enable wgpu_ray_tracing_invocation_reorder;

@ray_generation
fn main() {
    reorderThread(1.0, 2u);
}
",
        "error: automatic conversions cannot convert elements of `{AbstractFloat}` to `u32`
  ┌─ wgsl:6:19
  │
6 │     reorderThread(1.0, 2u);
  │                   ^^^ this expression has type {AbstractFloat}

",
    );
}

/// Hit object built-ins reject pointers to anything but a hit object.
#[test]
fn check_ray_tracing_invocation_reorder_wrong_pointer() {
    check(
        "enable wgpu_ray_query;
enable wgpu_ray_tracing_invocation_reorder;

@compute @workgroup_size(1)
fn main() {
    var rq: ray_query;
    _ = hitObjectIsHit(&rq);
}
",
        "error: hit object operation is done on a pointer to a non-hit-object
  ┌─ wgsl:7:24
  │
7 │     _ = hitObjectIsHit(&rq);
  │                        ^^^ hit object pointer is invalid

",
    );
}

#[test]
fn f16_conversion_overflow() {
    // Converting a value outside the finite range of `f16` in a
    // const-expression is a shader-creation error. This used to panic when the
    // resulting infinity was converted to an integer (#9499).
    check_error_matches(
        "enable f16; const x: f16 = f16(65520i); const y: i32 = i32(x);",
        "overflowed",
    );
    for value in ["65520i", "-65520i", "65535u", "1e10f", "100000i"] {
        check_error_matches(
            &format!("enable f16; const x: f16 = f16({value});"),
            "overflowed",
        );
    }
    check_error_matches(
        "enable f16; const x: f16 = 70000;",
        "cannot represent the abstract value",
    );

    // The largest finite `f16` values still convert, in both directions.
    check_success("enable f16; const x: f16 = f16(65504i); const y: i32 = i32(x);");
    check_success("enable f16; const x: f16 = f16(-65504i); const y: u32 = u32(x);");
    check_success("enable f16; const x: f16 = 65504; const y: f16 = f16(65519u);");
}

/// Checks that `rayQueryGetCurrentTMax` accepts a ray query pointer and returns an `f32`.
#[test]
fn ray_query_current_t_max() {
    check_success(
        "
            enable wgpu_ray_query;

            @compute @workgroup_size(1)
            fn main() {
                var rq: ray_query;
                let t_max: f32 = rayQueryGetCurrentTMax(&rq);
            }
        ",
    );
}

/// Checks that `rayQueryGetCurrentTMax` rejects arguments that are not pointers to a ray query.
#[test]
fn ray_query_current_t_max_invalid_pointer() {
    for argument in ["&value", "1.0"] {
        check_error_matches(
            &format!(
                "
                    enable wgpu_ray_query;

                    @compute @workgroup_size(1)
                    fn main() {{
                        var value: f32;
                        let t_max = rayQueryGetCurrentTMax({argument});
                    }}
                "
            ),
            "ray query operation is done on a pointer to a non-ray-query",
        );
    }
}

/// Checks that `rayQueryGetCurrentTMax` rejects extra arguments.
#[test]
fn ray_query_current_t_max_argument_count() {
    check_error_matches(
        "
            enable wgpu_ray_query;

            @compute @workgroup_size(1)
            fn main() {
                var rq: ray_query;
                let t_max = rayQueryGetCurrentTMax(&rq, 1.0);
            }
        ",
        "wrong number of arguments: expected 1, found 2",
    );
}
