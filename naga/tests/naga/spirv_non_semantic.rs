use std::io::Write;
use std::process::{Command, Stdio};

use naga::back::spv;
use naga::compact::KeepUnused;
use naga_test::*;

const DIR_IN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/in");

#[cfg_attr(miri, ignore)]
#[test]
fn spirv_validate_non_semantic_debug_info() {
    let _ = env_logger::try_init();

    for input in Input::files_in_dir("wgsl", &["wgsl"], DIR_IN) {
        let params = input.read_parameters(DIR_IN);
        let targets = params.targets.unwrap();
        if !targets.contains(Targets::SPIRV) {
            continue;
        }

        let name = input.file_name.display().to_string();
        let source = input.read_source(DIR_IN, true).replace('\r', "");

        let mut capabilities = params.capabilities.unwrap_or_default();
        if capabilities == naga::valid::Capabilities::all() {
            let mut allowed = naga::valid::Capabilities::all();
            if targets.contains(Targets::GLSL) {
                allowed &= naga::back::glsl::supported_capabilities();
            }
            if targets.contains(Targets::HLSL) {
                allowed &= naga::back::hlsl::supported_capabilities();
            }
            allowed &= spv::supported_capabilities();
            allowed |= naga::valid::Capabilities::TEXTURE_EXTERNAL;
            if targets.contains(Targets::WGSL) {
                allowed &= naga::back::wgsl::supported_capabilities();
            }
            if targets.contains(Targets::METAL) {
                allowed &= naga::back::msl::supported_capabilities();
            }
            capabilities = allowed;
        }

        let mut frontend = naga::front::wgsl::Frontend::new_with_options((&params.wgsl_in).into());
        let mut module = frontend.parse(&source).unwrap_or_else(|e| {
            panic!(
                "{}",
                e.emit_to_string_with_path(
                    &source,
                    &input.input_path(DIR_IN).display().to_string(),
                )
            )
        });

        let validation_flags = if targets.contains(Targets::NO_VALIDATION) {
            naga::valid::ValidationFlags::empty()
        } else {
            naga::valid::ValidationFlags::all()
        };

        let _ = naga::valid::Validator::new(validation_flags, capabilities)
            .validate(&module)
            .unwrap_or_else(|err| panic!("Validation failed on `{name}`:\n{err:?}"));

        naga::compact::compact(&mut module, KeepUnused::No);

        let info = naga::valid::Validator::new(validation_flags, capabilities)
            .validate(&module)
            .unwrap_or_else(|err| {
                panic!("Post-compaction validation failed on `{name}`:\n{err:?}")
            });

        let shared_info = WriterSharedOptions {
            mesh_output_validation: params.mesh_output_validation,
            task_limits: params.task_limits,
            bounds_checks_policies: params.bounds_check_policies,
        };

        let debug_info = Some(spv::DebugInfo {
            source_code: &source,
            file_name: &name,
            language: spv::SourceLanguage::Unknown,
        });

        let mut options = params.spv.to_options(&shared_info, debug_info);
        options.flags |= spv::WriterFlags::DEBUG_INFO_NON_SEMANTIC;

        let (module, info) = naga::back::pipeline_constants::process_overrides(
            &module,
            &info,
            None,
            &params.pipeline_constants,
        )
        .expect("override evaluation failed");

        if params.spv.separate_entry_points {
            for ep in &module.entry_points {
                let pipeline_options = spv::PipelineOptions {
                    entry_point: ep.name.clone(),
                    shader_stage: ep.stage,
                };
                check_non_semantic_spv(&name, &module, &info, &options, Some(&pipeline_options));
            }
        } else {
            check_non_semantic_spv(&name, &module, &info, &options, None);
        }
    }
}

fn check_non_semantic_spv(
    name: &str,
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    options: &spv::Options<'_>,
    pipeline_options: Option<&spv::PipelineOptions>,
) {
    let words = spv::write_vec(module, info, options, pipeline_options)
        .unwrap_or_else(|e| panic!("Non-semantic SPIR-V write failed for `{name}`: {e}"));

    // FIXME: rspirv fails on OpExtInst outside block:
    // "consumer error: found instruction `"ExtInst"` not inside block"
    // which isnt invalid (https://github.com/gfx-rs/rspirv/issues/272)
    // so we cannot check if OpLine is within (we still spir-val)

    // let parsed = rspirv::dr::load_words(words.clone())
    //     .unwrap_or_else(|e| panic!("Failed to decode SPIR-V for `{name}`: {e}"));

    // let has_non_semantic_import = parsed.ext_inst_imports.iter().any(|inst| {
    //     inst.operands.iter().any(|op| {
    //         matches!(
    //             op,
    //             rspirv::dr::Operand::LiteralString(s)
    //                 if s == "NonSemantic.Shader.DebugInfo.100"
    //         )
    //     })
    // });
    // assert!(
    //     has_non_semantic_import,
    //     "Missing NonSemantic.Shader.DebugInfo.100 import in `{name}`"
    // );

    // let has_legacy_debug = parsed.all_inst_iter().any(|inst| {
    //     matches!(
    //         inst.class.opcode,
    //         rspirv::spirv::Op::Source
    //             | rspirv::spirv::Op::SourceContinued
    //             | rspirv::spirv::Op::Line
    //             | rspirv::spirv::Op::NoLine
    //     )
    // });

    // assert!(
    //     !has_legacy_debug,
    //     "Found legacy OpSource/OpLine alongside non-semantic debug info in `{name}`"
    // );

    run_spirv_val(name, &words);

    let dis = run_spirv_dis(name, &words);

    for bad in ["OpSource", "OpSourceContinued", "OpLine", "OpNoLine"] {
        assert!(
            !dis.lines()
                .any(|l| l.split_whitespace().next() == Some(bad)),
            "Found legacy {bad} in `{name}`"
        );
    }

    let debug_set = dis
        .lines()
        .find_map(|l| {
            let mut p = l.split_whitespace();
            let id = p.next()?;
            (p.next() == Some("=")
                && p.next() == Some("OpExtInstImport")
                && p.next() == Some("\"NonSemantic.Shader.DebugInfo.100\""))
            .then_some(id)
        })
        .unwrap_or_else(|| panic!("Missing NonSemantic.Shader.DebugInfo.100 import in `{name}`"));

    if words[1] < 0x0001_0600 {
        assert!(
            dis.lines().any(|l| {
                let mut p = l.split_whitespace();
                p.next() == Some("OpExtension") && p.next() == Some("\"SPV_KHR_non_semantic_info\"")
            }),
            "Missing SPV_KHR_non_semantic_info extension in `{name}`"
        );
    }

    for op in ["DebugSource", "DebugCompilationUnit"] {
        assert!(
            dis.lines().any(|l| {
                let mut p = l.split_whitespace();
                matches!(
                    (p.next(), p.next(), p.next(), p.next(), p.next(), p.next()),
                    (Some(_), Some("="), Some("OpExtInst"), Some(_), Some(set), Some(inst))
                        if set == debug_set && inst == op
                )
            }),
            "Missing {op} in `{name}`"
        );
    }
}

fn run_spirv_val(name: &str, words: &[u32]) {
    let major = (words[1] >> 16) & 0xff;
    let minor = (words[1] >> 8) & 0xff;
    let target_env = format!("spv{major}.{minor}");

    let mut child = Command::new("spirv-val")
        .args(["--target-env", &target_env, "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("Failed to execute spirv-val. Install it via the Vulkan SDK.");

    child
        .stdin
        .take()
        .unwrap()
        .write_all(bytemuck::cast_slice(words))
        .unwrap();

    let output = child.wait_with_output().unwrap();
    if !output.status.success() {
        panic!(
            "spirv-val failed for `{name}`:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

fn run_spirv_dis(name: &str, words: &[u32]) -> String {
    let mut child = Command::new("spirv-dis")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("Failed to execute spirv-dis. Install it via the Vulkan SDK.");

    child
        .stdin
        .take()
        .unwrap()
        .write_all(bytemuck::cast_slice(words))
        .unwrap();

    let output = child.wait_with_output().unwrap();
    if !output.status.success() {
        panic!(
            "spirv-dis failed for `{name}`:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    String::from_utf8(output.stdout).unwrap()
}
