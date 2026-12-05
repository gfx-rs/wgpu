#![cfg(all(feature = "wgsl-in", msl_out))]

use naga::back::msl;
use naga::front::wgsl;
use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};
use naga::valid::{Capabilities, ValidationFlags, Validator};

#[test]
fn read_zero_skip_write_nested_pointer_calls() {
    const CALL: &str = "set_value(&values[index]);";

    let options = msl::Options {
        bounds_check_policies: BoundsCheckPolicies {
            index: BoundsCheckPolicy::ReadZeroSkipWrite,
            ..Default::default()
        },
        ..Default::default()
    };
    let pipeline_options = msl::PipelineOptions::default();

    for body in [
        format!("{{ {CALL} }}"),
        format!("if index == 0u {{ {CALL} }}"),
        format!("if index == 1u {{}} else {{ {CALL} }}"),
        format!("switch index {{ case 1u: {{}} default: {{ {CALL} }} }}"),
        format!("loop {{ {CALL} break; }}"),
        format!("loop {{ continuing {{ {CALL} break if true; }} }}"),
    ] {
        let source = format!(
            r"
fn set_value(p: ptr<function, i32>) {{
    *p = 1;
}}

@compute @workgroup_size(1)
fn main() {{
    var values: array<i32, 4>;
    var index = 0u;
    {body}
}}
"
        );
        let module = wgsl::parse_str(&source).unwrap();
        let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap();
        let (output, _) = msl::write_string(&module, &info, &options, &pipeline_options).unwrap();

        assert!(
            output.contains("int oob = {};") && output.contains(" : oob);"),
            "missing fallback for `{body}`:\n{output}"
        );
    }
}
