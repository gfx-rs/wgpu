#![cfg(all(feature = "wgsl-in", hlsl_out))]

use naga::{
    back::hlsl,
    valid::{Capabilities, ValidationFlags, Validator},
};

#[test]
fn subgroup_builtins_in_input_struct() {
    let wgsl = r#"
        struct SubgroupInputs {
            @builtin(global_invocation_id) global_id: vec3<u32>,
            @builtin(subgroup_size) wave_size: u32,
            @builtin(subgroup_invocation_id) wave_lane: u32,
            @builtin(num_subgroups) subgroup_count: u32,
            @builtin(subgroup_id) wave_id: u32,
        }

        var<workgroup> tally: atomic<u32>;

        @compute @workgroup_size(64)
        fn main(invocation: SubgroupInputs) {
            atomicAdd(&tally, invocation.wave_size + invocation.wave_lane
                + invocation.subgroup_count + invocation.wave_id + invocation.global_id.x);
        }
    "#;

    let module = naga::front::wgsl::parse_str(wgsl).unwrap();
    let info = Validator::new(ValidationFlags::all(), Capabilities::SUBGROUP)
        .validate(&module)
        .unwrap();
    let options = hlsl::Options {
        shader_model: hlsl::ShaderModel::V6_0,
        ..Default::default()
    };
    let mut output = String::new();
    hlsl::Writer::new(&mut output, &options, &hlsl::PipelineOptions::default())
        .write(&module, &info, None)
        .unwrap();

    assert!(
        output.contains("void main(ComputeInput_main computeinput_main)"),
        "{output}"
    );
    let (_, interface) = output.split_once("struct ComputeInput_main {").unwrap();
    let (fields, _) = interface.split_once("};").unwrap();
    assert_eq!(fields.matches(';').count(), 2, "{output}");
    assert!(fields.contains(" : SV_DispatchThreadID;"), "{output}");
    assert!(fields.contains(" : SV_GroupIndex;"), "{output}");
    assert!(
        output.contains(concat!(
            "SubgroupInputs invocation = { computeinput_main.global_id, ",
            "WaveGetLaneCount(), WaveGetLaneIndex(), ",
            "(64u + WaveGetLaneCount() - 1u) / WaveGetLaneCount(), ",
            "computeinput_main.local_invocation_index / WaveGetLaneCount() };"
        )),
        "{output}"
    );
    assert!(
        output.contains("if (computeinput_main.local_invocation_index == 0)"),
        "{output}"
    );
    assert!(output.contains("invocation.wave_id"), "{output}");
}
