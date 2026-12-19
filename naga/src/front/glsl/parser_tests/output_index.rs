use super::{parse_and_validate, ErrorKind, Frontend, Options, ShaderStage};
use crate::valid::{Capabilities, ValidationFlags, Validator};

#[test]
fn fragment_output_indices() {
    let module = Frontend::default()
        .parse(
            &Options::from(ShaderStage::Fragment),
            include_str!("../../../../tests/in/glsl/output-index-zero.frag"),
        )
        .unwrap();
    Validator::new(
        ValidationFlags::all(),
        Capabilities::all() - Capabilities::DUAL_SOURCE_BLENDING,
    )
    .validate(&module)
    .unwrap();

    for first_index in ["", ",index=0"] {
        let source = alloc::format!(
            r#"
            #version 450
            layout(location=0{first_index}) out vec4 a;
            layout(location=0,index=1) out vec4 b;
            void main() {{
                a = vec4(1.0);
                b = vec4(0.5);
            }}
        "#
        );
        parse_and_validate(&source, ShaderStage::Fragment);
    }
}

#[test]
fn invalid_index_qualifiers() {
    for (stage, storage, layout, message) in [
        (
            ShaderStage::Vertex,
            "in",
            "location=0,index=0",
            "index is only valid on fragment outputs",
        ),
        (
            ShaderStage::Vertex,
            "out",
            "location=0,index=0",
            "index is only valid on fragment outputs",
        ),
        (
            ShaderStage::Fragment,
            "in",
            "location=0,index=0",
            "index is only valid on fragment outputs",
        ),
        (
            ShaderStage::Fragment,
            "out",
            "index=0",
            "index requires an explicit location",
        ),
    ] {
        let source = alloc::format!(
            r#"
            #version 450
            layout({layout}) {storage} vec4 a;
            void main() {{}}
        "#
        );
        let error = Frontend::default()
            .parse(&Options::from(stage), &source)
            .unwrap_err();
        assert!(matches!(
            &error.errors[0].kind,
            ErrorKind::SemanticError(actual) if actual == message
        ));
    }
}

#[test]
fn unrelated_fragment_output_is_not_a_blend_source() {
    for source in [
        r#"
        #version 450
        layout(location=0) out vec4 a;
        layout(location=0,index=1) out vec4 b;
        layout(location=1,index=0) out vec4 c;
        void main() {}
        "#,
        r#"
        #version 450
        layout(location=0) out vec4 a[2];
        layout(location=0,index=1) out vec4 b;
        void main() {}
        "#,
    ] {
        let module = Frontend::default()
            .parse(&Options::from(ShaderStage::Fragment), source)
            .unwrap();
        let output = module.entry_points[0].function.result.as_ref().unwrap();
        let crate::TypeInner::Struct { ref members, .. } = module.types[output.ty].inner else {
            panic!("missing output struct");
        };
        assert!(members.iter().any(|member| matches!(
            member.binding,
            Some(crate::Binding::Location {
                location: 1,
                blend_src: None,
                ..
            })
        )));
    }
}
