use std::process::Command;

/// Path to the built `naga` binary, provided by cargo to integration tests.
fn naga() -> Command {
    Command::new(env!("CARGO_BIN_EXE_naga"))
}

/// Write `contents` to `<temp_dir>/<dir>/<name>`, creating directories as needed.
fn write_tmp(dir: &str, name: &str, contents: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(dir);
    std::fs::create_dir_all(&d).unwrap();
    let p = d.join(name);
    std::fs::write(&p, contents).unwrap();
    p
}

/// A small WGSL module with a vertex + fragment entry and a bound resource,
/// broad enough to emit to every backend.
const TRIANGLE_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> tint: vec4<f32>;
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i), 0.0, 0.0, 1.0);
}
@fragment fn fs_main() -> @location(0) vec4<f32> { return tint; }
"#;

/// A sample partial JSON config (mirrors the README example): only the specified
/// keys are applied, everything else uses defaults.
const SAMPLE_CONFIG_JSON: &str = r#"{
  "spv_out": { "lang_version": [1, 3], "force_loop_bounding": false },
  "msl": { "lang_version": [2, 0] }
}"#;

// ── stdout output (`-` + --output-kind) ──────────────────────────────────────

#[test]
fn stdout_output_wgsl() {
    let src = write_tmp("naga_cli_stdout_wgsl", "in.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .arg(&src)
        .args(["-", "--output-kind", "wgsl"])
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(String::from_utf8_lossy(&r.stdout).contains("fn "));
}

#[test]
fn stdout_output_spv_magic() {
    let src = write_tmp("naga_cli_stdout_spv", "in.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .arg(&src)
        .args(["-", "--output-kind", "spv"])
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert_eq!(&r.stdout[0..4], &[0x03, 0x02, 0x23, 0x07]);
}

#[test]
fn stdout_requires_output_kind() {
    let src = write_tmp("naga_cli_stdout_nokind", "in.wgsl", TRIANGLE_WGSL);
    let r = naga().arg(&src).arg("-").output().unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("output-kind"));
}

#[test]
fn stdout_dxc_requires_entry_point() {
    let src = write_tmp("naga_cli_stdout_dxc", "in.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .arg(&src)
        .args(["-", "--output-kind", "hlsl", "--dxc"])
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(
        String::from_utf8_lossy(&r.stderr).contains("requires --entry-point"),
        "{}",
        String::from_utf8_lossy(&r.stderr)
    );
}

#[test]
fn stdout_rejects_json_format() {
    let src = write_tmp("naga_cli_stdout_json", "in.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .arg(&src)
        .args(["-", "--output-kind", "spv", "--format", "json"])
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr)
        .to_lowercase()
        .contains("stdout"));
}

#[test]
fn output_language_matrix_from_wgsl() {
    let src = write_tmp("naga_cli_p7_out", "in.wgsl", TRIANGLE_WGSL);
    let dir = src.parent().unwrap().to_path_buf();

    struct Case {
        file: &'static str,
        args: &'static [&'static str],
        check: fn(&[u8]) -> bool,
    }
    let cases: &[Case] = &[
        // IR debug dump: starts with "Module {", always contains "("
        Case {
            file: "out.txt",
            args: &[],
            check: |b| String::from_utf8_lossy(b).contains("Module"),
        },
        // Bincode IR: non-empty binary blob; round-trip fidelity is validated by cross_language_conversions.
        Case {
            file: "out.bin",
            args: &[],
            check: |b| b.len() > 16,
        },
        // MSL: header comment contains "metal"
        Case {
            file: "out.metal",
            args: &[],
            check: |b| {
                let s = String::from_utf8_lossy(b);
                s.contains("metal") || s.contains("[[")
            },
        },
        // SPIR-V binary (magic 0x07230203, little-endian)
        Case {
            file: "out.spv",
            args: &[],
            check: |b| b.len() >= 4 && b[0..4] == [0x03, 0x02, 0x23, 0x07],
        },
        // .spirv alias — same magic
        Case {
            file: "out.spirv",
            args: &[],
            check: |b| b.len() >= 4 && b[0..4] == [0x03, 0x02, 0x23, 0x07],
        },
        // Graphviz DOT
        Case {
            file: "out.dot",
            args: &[],
            check: |b| String::from_utf8_lossy(b).contains("digraph"),
        },
        // HLSL: must contain a cbuffer/register binding declaration
        Case {
            file: "out.hlsl",
            args: &[],
            check: |b| {
                let s = String::from_utf8_lossy(b);
                s.contains("register(") || s.contains("cbuffer")
            },
        },
        // WGSL round-trip: contains a function
        Case {
            file: "out.wgsl",
            args: &[],
            check: |b| String::from_utf8_lossy(b).contains("fn "),
        },
        // GLSL vertex (needs single entry point)
        Case {
            file: "out.vert",
            args: &["--entry-point", "vs_main"],
            check: |b| String::from_utf8_lossy(b).contains("#version"),
        },
        // GLSL fragment (needs single entry point)
        Case {
            file: "out.frag",
            args: &["--entry-point", "fs_main"],
            check: |b| String::from_utf8_lossy(b).contains("#version"),
        },
    ];
    for c in cases {
        let out = dir.join(c.file);
        let r = naga().arg(&src).arg(&out).args(c.args).output().unwrap();
        assert!(
            r.status.success(),
            "{}: {}",
            c.file,
            String::from_utf8_lossy(&r.stderr)
        );
        let bytes = std::fs::read(&out).unwrap();
        assert!(
            (c.check)(&bytes),
            "{} signature mismatch (len={})",
            c.file,
            bytes.len()
        );
    }
}

#[test]
fn compute_wgsl_to_comp_glsl() {
    // A compute-only shader → .comp (GLSL compute extension), assert #version header.
    let src = write_tmp(
        "naga_cli_p7_comp",
        "cs.wgsl",
        "@compute @workgroup_size(1) fn main() {}",
    );
    let dir = src.parent().unwrap().to_path_buf();
    let out = dir.join("out.comp");
    let r = naga().arg(&src).arg(&out).output().unwrap();
    assert!(
        r.status.success(),
        "comp: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    let text = std::fs::read_to_string(&out).unwrap();
    assert!(
        text.contains("#version"),
        "out.comp should contain #version, got: {text}"
    );
}

#[test]
fn input_language_matrix() {
    let dir = std::env::temp_dir().join("naga_cli_p7_in");
    std::fs::create_dir_all(&dir).unwrap();

    // 1. WGSL input — validate only (no output path).
    let wgsl = write_tmp(
        "naga_cli_p7_in",
        "a.wgsl",
        "@compute @workgroup_size(1) fn main() {}",
    );
    assert!(naga().arg(&wgsl).output().unwrap().status.success());

    // 2. GLSL input (fragment stage via --input-kind/--shader-stage).
    let glsl = write_tmp(
        "naga_cli_p7_in",
        "a.frag",
        "#version 450\nlayout(location=0) out vec4 c;\nvoid main(){ c=vec4(1.0); }",
    );
    let r = naga()
        .args(["--input-kind", "glsl", "--shader-stage", "frag"])
        .arg(&glsl)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "glsl: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    // 3. SPIR-V input — produce via wgsl→spv, then read back.
    let spv = dir.join("a.spv");
    assert!(naga()
        .arg(&wgsl)
        .arg(&spv)
        .output()
        .unwrap()
        .status
        .success());
    let r = naga().arg(&spv).output().unwrap();
    assert!(
        r.status.success(),
        "spv-in: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    // 4. Bincode IR input — produce via wgsl→bin, then read back.
    let bin = dir.join("a.bin");
    assert!(naga()
        .arg(&wgsl)
        .arg(&bin)
        .output()
        .unwrap()
        .status
        .success());
    let r = naga().arg(&bin).output().unwrap();
    assert!(
        r.status.success(),
        "bin-in: {}",
        String::from_utf8_lossy(&r.stderr)
    );
}

#[test]
fn cross_language_conversions() {
    let dir = std::env::temp_dir().join("naga_cli_p7_cross");
    std::fs::create_dir_all(&dir).unwrap();
    let wgsl = write_tmp(
        "naga_cli_p7_cross",
        "a.wgsl",
        "@compute @workgroup_size(1) fn main() {}",
    );

    // spv -> wgsl
    let spv = dir.join("a.spv");
    assert!(naga()
        .arg(&wgsl)
        .arg(&spv)
        .output()
        .unwrap()
        .status
        .success());
    let out_wgsl = dir.join("from_spv.wgsl");
    let r = naga().arg(&spv).arg(&out_wgsl).output().unwrap();
    assert!(
        r.status.success(),
        "spv->wgsl: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(
        std::fs::read_to_string(&out_wgsl).unwrap().contains("fn "),
        "spv->wgsl missing fn"
    );

    // bin -> txt
    let bin = dir.join("a.bin");
    assert!(naga()
        .arg(&wgsl)
        .arg(&bin)
        .output()
        .unwrap()
        .status
        .success());
    let out_txt = dir.join("from_bin.txt");
    let r = naga().arg(&bin).arg(&out_txt).output().unwrap();
    assert!(
        r.status.success(),
        "bin->txt: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(
        std::fs::read_to_string(&out_txt)
            .unwrap()
            .contains("Module"),
        "bin->txt missing Module"
    );

    // glsl -> spv
    let glsl = write_tmp(
        "naga_cli_p7_cross",
        "a.frag",
        "#version 450\nlayout(location=0) out vec4 c;\nvoid main(){ c=vec4(1.0); }",
    );
    let out_spv = dir.join("from_glsl.spv");
    let r = naga()
        .args(["--input-kind", "glsl", "--shader-stage", "frag"])
        .arg(&glsl)
        .arg(&out_spv)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "glsl->spv: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    let spv_bytes = std::fs::read(&out_spv).unwrap();
    assert_eq!(
        &spv_bytes[0..4],
        &[0x03, 0x02, 0x23, 0x07],
        "glsl->spv bad magic"
    );
}

#[test]
fn force_loop_bounding_flag_applies_to_spv() {
    // A shader whose SPIR-V differs when loop bounding is off vs on would be ideal,
    // but at minimum assert the flag parses, is accepted, and compiles successfully.
    let dir = std::env::temp_dir().join("naga_cli_p3_flb");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(
        &src,
        "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
    )
    .unwrap();
    let out = dir.join("s.spv");
    let r = naga()
        .arg(&src)
        .arg(&out)
        .arg("--force-loop-bounding")
        .arg("false")
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert_eq!(
        &std::fs::read(&out).unwrap()[0..4],
        &[0x03, 0x02, 0x23, 0x07]
    );
}

#[test]
fn zero_init_flag_accepts_modes() {
    for mode in ["native", "polyfill", "none"] {
        let out = naga().arg("--help").output().unwrap(); // ensure binary exists
        assert!(out.status.success());
        // parse-only check via a compile:
        let dir = std::env::temp_dir().join("naga_cli_p3_zi");
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("s.wgsl");
        std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
        let dst = dir.join(format!("s_{mode}.spv"));
        let r = naga()
            .arg(&src)
            .arg(&dst)
            .arg("--zero-initialize-workgroup-memory")
            .arg(mode)
            .output()
            .unwrap();
        assert!(
            r.status.success(),
            "mode {mode} stderr: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
}

#[test]
fn config_nested_common_flat_json() {
    let dir = std::env::temp_dir().join("naga_cli_p3_cfg");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(
        &src,
        "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
    )
    .unwrap();
    let out = dir.join("s.spv");
    // serde(flatten) keeps common keys flat inside spv_out:
    let r = naga()
        .arg(&src)
        .arg(&out)
        .arg("--config-json")
        .arg(r#"{"spv_out":{"force_loop_bounding":false}}"#)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
}

#[test]
fn config_json_and_common_flag_are_exclusive() {
    let out = naga()
        .arg("in.wgsl")
        .arg("--config-json")
        .arg("{}")
        .arg("--force-loop-bounding")
        .arg("false")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("cannot be used with"),
        "expected clap conflict error, got: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn config_json_matches_equivalent_flag() {
    let dir = std::env::temp_dir().join("naga_cli_p2_config");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(
        &src,
        "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
    )
    .unwrap();
    let out_flag = dir.join("flag.spv");
    let out_cfg = dir.join("cfg.spv");

    // Via flag:
    let a = naga()
        .arg(&src)
        .arg(&out_flag)
        .arg("--spirv-version")
        .arg("1.5")
        .output()
        .unwrap();
    assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));

    // Via config-json (same lang_version):
    let b = naga()
        .arg(&src)
        .arg(&out_cfg)
        .arg("--config-json")
        .arg(r#"{"spv_out":{"lang_version":[1,5]}}"#)
        .output()
        .unwrap();
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));

    assert_eq!(
        std::fs::read(&out_flag).unwrap(),
        std::fs::read(&out_cfg).unwrap()
    );
}

#[test]
fn hlsl_multisampled_disables_conservative_depth() {
    let src = write_tmp(
        "naga_cli_hlsl_multisampled",
        "s.wgsl",
        "@fragment @early_depth_test(greater_equal) \
         fn main(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 { return pos.z; }",
    );
    let hlsl = |name: &str, args: &[&str]| {
        let out = src.with_file_name(name);
        let r = naga().arg(&src).arg(&out).args(args).output().unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        std::fs::read_to_string(out).unwrap()
    };

    assert!(hlsl("default.hlsl", &[]).contains("SV_DepthGreaterEqual"));
    let flag = hlsl("flag.hlsl", &["--hlsl-multisampled"]);
    assert!(!flag.contains("SV_DepthGreaterEqual"));
    assert!(flag.contains("SV_Depth"));
    let cfg = hlsl(
        "cfg.hlsl",
        &["--config-json", r#"{"hlsl_multisampled":true}"#],
    );
    assert_eq!(flag, cfg);
}

#[test]
fn config_conflicts_with_option_flag() {
    let out = naga()
        .arg("in.wgsl")
        .arg("--config-json")
        .arg("{}")
        .arg("--spirv-version")
        .arg("1.5")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("cannot be used with"),
        "expected clap conflict error, got: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn config_and_config_json_mutually_exclusive() {
    let out = naga()
        .arg("in.wgsl")
        .arg("--config")
        .arg("x.json")
        .arg("--config-json")
        .arg("{}")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("cannot be used with"),
        "expected clap conflict error, got: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn config_conflicts_with_compact_flag() {
    // Processing flags (compact/-g/spirv-*/dxc) are config keys now, so passing them
    // as flags alongside --config is a hard conflict.
    let dir = std::env::temp_dir().join("naga_cli_cfg_compact_conflict");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let out = dir.join("o.spv");
    let r = naga()
        .arg(&src)
        .arg(&out)
        .arg("--config-json")
        .arg(r#"{"spv_out":{"lang_version":[1,3]}}"#)
        .arg("--compact")
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("cannot be used with"));
}

#[test]
fn config_conflicts_with_dxc_flag() {
    let dir = std::env::temp_dir().join("naga_cli_cfg_dxc_conflict");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let out = dir.join("o.hlsl");
    let r = naga()
        .arg(&src)
        .arg(&out)
        .args(["--config-json", "{}", "--dxc"])
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("cannot be used with"));
}

#[test]
fn config_drives_compact() {
    // Setting compact via the config JSON (rather than the flag) still works.
    let dir = std::env::temp_dir().join("naga_cli_cfg_drives_compact");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let out = dir.join("o.spv");
    let r = naga()
        .arg(&src)
        .arg(&out)
        .args([
            "--config-json",
            r#"{"compact":true,"spv_out":{"lang_version":[1,3]}}"#,
        ])
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert_eq!(
        &std::fs::read(&out).unwrap()[0..4],
        &[0x03, 0x02, 0x23, 0x07]
    );
}

#[test]
fn before_compaction_conflicts_with_config() {
    // Every flag is exclusive with --config, including --before-compaction.
    let dir = std::env::temp_dir().join("naga_cli_cfg_before_compaction");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let out = dir.join("o.spv");
    let r = naga()
        .arg(&src)
        .arg(&out)
        .args(["--config-json", "{}"])
        .arg("--before-compaction")
        .arg(dir.join("pre.txt"))
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("cannot be used with"));
}

#[test]
fn help_lists_all_options() {
    let out = naga().arg("--help").output().unwrap();
    assert!(out.status.success());
    let help = String::from_utf8(out.stdout).unwrap();
    for flag in [
        "--validate",
        "--index-bounds-check-policy",
        "--buffer-bounds-check-policy",
        "--image-load-bounds-check-policy",
        "--entry-point",
        "--glsl-version",
        "--hlsl-shader-model",
        "--spirv-version",
        "--shader-stage",
        "--input-kind",
        "--output-kind",
        "--metal-version",
        "--keep-coordinate-space",
        "--compact",
        "--bulk-validate",
        "--override",
        "--defines",
        "--capabilities",
        "--task-limits",
        "--validate-mesh-output",
    ] {
        assert!(help.contains(flag), "help missing {flag}\n---\n{help}");
    }
}

#[test]
fn validates_wgsl_from_file() {
    let dir = std::env::temp_dir().join("naga_cli_phase1_validate");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("ok.wgsl");
    std::fs::write(
        &src,
        "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
    )
    .unwrap();

    let out = naga().arg(&src).output().unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("Validation successful"));
}

#[test]
fn compiles_wgsl_to_spv() {
    let dir = std::env::temp_dir().join("naga_cli_phase1_spv");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    let dst = dir.join("s.spv");
    std::fs::write(
        &src,
        "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
    )
    .unwrap();

    let out = naga().arg(&src).arg(&dst).output().unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = std::fs::read(&dst).unwrap();
    // SPIR-V magic number 0x07230203, little-endian.
    assert_eq!(&bytes[0..4], &[0x03, 0x02, 0x23, 0x07]);
}

#[test]
fn reads_wgsl_from_stdin() {
    use std::io::Write;
    // `-` reads from stdin; --input-kind names the format (no extension to infer).
    let mut child = naga()
        .args(["-", "--input-kind", "wgsl"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("Validation successful"));
}

#[test]
fn stdin_requires_input_kind() {
    // `-` with no --input-kind has no way to know the format.
    let out = naga().arg("-").output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("input-kind"));
}

#[test]
fn input_kind_conflicts_with_config() {
    // The --input-kind FLAG is exclusive with --config (like every flag). The format is
    // set via the config's `input_kind` key instead (see config_drives_stdin_stdout).
    let out = naga()
        .args(["-", "--input-kind", "wgsl", "--config-json", "{}"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot be used with"));
}

#[test]
fn config_drives_stdin_stdout() {
    // stdin/stdout `-` work in config mode: the input/output formats come from the config's
    // `input_kind`/`output_kind` keys (the flags stay exclusive with --config).
    use std::io::Write;
    let mut child = naga()
        .args([
            "-",
            "-",
            "--config-json",
            r#"{"input_kind":"wgsl","output_kind":"spv"}"#,
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"@compute @workgroup_size(1) fn main() {}")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(&out.stdout[0..4], &[0x03, 0x02, 0x23, 0x07]);
}

#[test]
fn config_drives_json_format() {
    // The --format flag is exclusive with --config, but `format` is a config key, so
    // structured JSON output is reachable in config mode (the editor-integration case).
    let src = write_tmp(
        "naga_cli_cfg_format_json",
        "s.wgsl",
        "@compute @workgroup_size(1) fn main() {}",
    );
    let r = naga()
        .arg(&src)
        .args(["--config-json", r#"{"format":"json"}"#])
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(v["success"], true);
    assert_eq!(v["reflection"]["entryPoints"][0]["name"], "main");
}

#[test]
fn generates_debug_symbols_spv() {
    let dir = std::env::temp_dir().join("naga_cli_phase1_debug_spv");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("debug.wgsl");
    let dst = dir.join("debug.spv");
    std::fs::write(
        &src,
        "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
    )
    .unwrap();

    let out = naga().arg(&src).arg(&dst).arg("-g").output().unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = std::fs::read(&dst).unwrap();
    // SPIR-V magic number 0x07230203, little-endian.
    assert_eq!(
        &bytes[0..4],
        &[0x03, 0x02, 0x23, 0x07],
        "output is not valid SPIR-V"
    );
}

#[test]
fn glsl_input_stage_from_flag() {
    let dir = std::env::temp_dir().join("naga_cli_phase1_glsl");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("frag.glsl");
    std::fs::write(
        &src,
        "#version 450\nlayout(location=0) out vec4 c;\nvoid main() { c = vec4(1.0); }",
    )
    .unwrap();

    let out = naga()
        .args(["--input-kind", "glsl", "--shader-stage", "frag"])
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("Validation successful"),
        "stdout: {}",
        String::from_utf8_lossy(&out.stdout)
    );
}

#[test]
fn prints_config_schema() {
    let out = naga().arg("--print-config-schema").output().unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let schema = String::from_utf8(out.stdout).unwrap();
    let v: serde_json::Value = serde_json::from_str(&schema).unwrap();
    assert!(v.is_object());
    assert!(
        schema.contains("spv_out") || schema.contains("lang_version"),
        "schema: {schema}"
    );
}

/// Normalize snapshot output so comparisons are stable across platforms:
/// - line endings (git may check the golden files out as CRLF on Windows, binary emits LF),
/// - the binary name in clap's `Usage:` line, which is `naga.exe` on Windows.
fn norm(s: &str) -> String {
    s.replace("\r\n", "\n")
        .replace("naga.exe", "naga")
        .trim_end()
        .to_string()
}

#[test]
fn help_matches_snapshot() {
    let expected = include_str!("snapshots/help.txt");
    let out = naga().arg("--help").output().unwrap();
    let actual = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        norm(&actual),
        norm(expected),
        "--help output changed. If intentional, regenerate:\n\
         cargo run -q -p naga-cli -- --help > naga-cli/tests/snapshots/help.txt"
    );
}

#[test]
fn config_schema_matches_snapshot() {
    let expected = include_str!("snapshots/config-schema.json");
    let out = naga().arg("--print-config-schema").output().unwrap();
    assert!(out.status.success());
    let actual = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        norm(&actual),
        norm(expected),
        "--print-config-schema output changed (a naga Options field or schemars derive moved). \
         If intentional, regenerate:\n\
         cargo run -q -p naga-cli -- --print-config-schema > naga-cli/tests/snapshots/config-schema.json"
    );
}

#[test]
fn invalid_wgsl_error_json_matches_snapshot() {
    // Pins the structured `--format json` output for an invalid WGSL file (severity,
    // message, location {line,column,byteOffset,length}, labels, notes). The JSON carries
    // no file path or version, so it is stable across machines.
    let expected = include_str!("snapshots/invalid-wgsl-error.json");
    let src = write_tmp("naga_cli_invalid_err", "invalid.wgsl", "fn f( {");
    let out = naga()
        .arg(&src)
        .args(["--format", "json"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let actual = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        norm(&actual),
        norm(expected),
        "structured error JSON changed. If intentional (e.g. a naga diagnostic message or span \
         changed), regenerate:\n\
         printf 'fn f( {{' > /tmp/invalid.wgsl && \
         cargo run -q -p naga-cli -- /tmp/invalid.wgsl --format json > \
         naga-cli/tests/snapshots/invalid-wgsl-error.json"
    );
}

#[test]
fn json_format_valid_shader_reflection() {
    let dir = std::env::temp_dir().join("naga_cli_p4_ok");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let out = naga()
        .arg(&src)
        .args(["--format", "json"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["success"], true);
    assert_eq!(v["reflection"]["entryPoints"][0]["name"], "main");
    assert_eq!(v["diagnostics"].as_array().unwrap().len(), 0);
}

#[test]
fn json_format_parse_error() {
    let dir = std::env::temp_dir().join("naga_cli_p4_err");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("bad.wgsl");
    std::fs::write(&src, "fn f( { }").unwrap(); // parse error
    let out = naga()
        .arg(&src)
        .args(["--format", "json"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["success"], false);
    let diags = v["diagnostics"].as_array().unwrap();
    assert!(!diags.is_empty());
    assert_eq!(diags[0]["severity"], "error");
    assert!(!diags[0]["message"].as_str().unwrap().is_empty());
}

#[test]
fn text_format_unchanged_default() {
    // Without --format, behavior is text (validation success message on stdout).
    let dir = std::env::temp_dir().join("naga_cli_p4_text");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let out = naga().arg(&src).output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("Validation successful"));
}

#[test]
fn json_unknown_output_extension_keeps_stdout_pure() {
    let dir = std::env::temp_dir().join("naga_cli_p4_unkext");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let out = dir.join("s.xyz"); // unknown output extension
    let r = naga()
        .arg(&src)
        .arg(&out)
        .args(["--format", "json"])
        .output()
        .unwrap();
    // stdout must be exactly one parseable JSON doc (the notice goes to stderr):
    let v: serde_json::Value =
        serde_json::from_slice(&r.stdout).expect("stdout must be a single JSON document");
    assert!(v.get("success").is_some());
}

// ── Phase 7 Task 3: modes, bulk-validate, version, remaining option flags ─────

#[test]
fn version_flag_prints_version() {
    let out = naga().arg("--version").output().unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let expected_version = env!("CARGO_PKG_VERSION");
    assert!(
        stdout.contains(expected_version),
        "--version should contain '{}', got: {stdout}",
        expected_version
    );
}

/// A WGSL fragment shader with an invalid return type (f32 without @location) —
/// naga validation rejects it because entry-point return values must have bindings.
const INVALID_RETURN_WGSL: &str = "@fragment fn main() -> f32 { return 0.0; }";

#[test]
fn validate_flag_bitmask() {
    let src = write_tmp("naga_cli_p7t3_val", "invalid.wgsl", INVALID_RETURN_WGSL);

    // Default: validation is on → non-zero exit.
    let default = naga().arg(&src).output().unwrap();
    assert!(
        !default.status.success(),
        "invalid shader should fail validation by default; stdout: {}, stderr: {}",
        String::from_utf8_lossy(&default.stdout),
        String::from_utf8_lossy(&default.stderr)
    );

    // --validate 0 disables validation → exit 0 (shader is accepted without validating).
    let disabled = naga()
        .arg("--validate")
        .arg("0")
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        disabled.status.success(),
        "--validate 0 should disable validation and succeed; stderr: {}",
        String::from_utf8_lossy(&disabled.stderr)
    );

    // --validate <max-bits> keeps full validation on → non-zero exit again.
    // u32::MAX as a decimal string covers all ValidationFlags bits.
    let max_bits = u32::MAX.to_string();
    let all = naga()
        .arg("--validate")
        .arg(&max_bits)
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        !all.status.success(),
        "--validate {} (all bits) should still reject the invalid shader",
        max_bits
    );
}

#[test]
fn bulk_validate_success() {
    let a = write_tmp(
        "naga_cli_p7t3_bv_ok",
        "a.wgsl",
        "@compute @workgroup_size(1) fn main() {}",
    );
    let b = write_tmp(
        "naga_cli_p7t3_bv_ok",
        "b.wgsl",
        "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
    );

    let r = naga()
        .arg("--bulk-validate")
        .arg(&a)
        .arg(&b)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "--bulk-validate with two valid shaders should succeed; stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
}

#[test]
fn bulk_validate_reports_invalid() {
    let valid = write_tmp(
        "naga_cli_p7t3_bv_err",
        "valid.wgsl",
        "@compute @workgroup_size(1) fn main() {}",
    );
    // Deliberately malformed WGSL (parse error).
    let invalid = write_tmp("naga_cli_p7t3_bv_err", "invalid.wgsl", "fn f( { }");

    let r = naga()
        .arg("--bulk-validate")
        .arg(&valid)
        .arg(&invalid)
        .output()
        .unwrap();
    assert!(
        !r.status.success(),
        "--bulk-validate with one invalid shader should exit non-zero"
    );
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(
        stderr.contains("invalid.wgsl"),
        "--bulk-validate stderr should name the invalid file; got: {stderr}"
    );
}

#[test]
fn task_limits_accepted() {
    // codegen effect needs feature-specific shaders; this asserts the flag parses + plumbs to the backend option
    let src = write_tmp(
        "naga_cli_p7t3_tl",
        "cs.wgsl",
        "@compute @workgroup_size(1) fn main() {}",
    );
    let dir = src.parent().unwrap();
    let out = dir.join("cs.spv");

    let r = naga()
        .arg("--task-limits")
        .arg("8,8")
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "--task-limits 8,8 should be accepted; stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
}

#[test]
fn fake_missing_bindings_accepted() {
    // codegen effect needs feature-specific shaders; this asserts the flag parses + plumbs to the backend option
    let src = write_tmp(
        "naga_cli_p7t3_fmb",
        "cs.wgsl",
        "@compute @workgroup_size(1) fn main() {}",
    );
    let dir = src.parent().unwrap();
    let out = dir.join("cs.spv");

    let r = naga()
        .arg("--fake-missing-bindings")
        .arg("false")
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "--fake-missing-bindings false should be accepted; stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
}

#[test]
fn ray_query_initialization_tracking_accepted() {
    // codegen effect needs feature-specific shaders; this asserts the flag parses + plumbs to the backend option
    let src = write_tmp(
        "naga_cli_p7t3_rqit",
        "cs.wgsl",
        "@compute @workgroup_size(1) fn main() {}",
    );
    let dir = src.parent().unwrap();
    let out = dir.join("cs.spv");

    let r = naga()
        .arg("--ray-query-initialization-tracking")
        .arg("false")
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "--ray-query-initialization-tracking false should be accepted; stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
}

/// True if a tool is on PATH (tests skip when absent).
fn tool_on_path(name: &str) -> bool {
    which::which(name).is_ok()
}

#[test]
fn spirv_val_hook_when_available() {
    if !tool_on_path("spirv-val") {
        eprintln!("skipping spirv_val_hook_when_available: spirv-val not on PATH");
        return;
    }
    let dir = std::env::temp_dir().join("naga_cli_p5_val");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let out = dir.join("s.spv");
    let r = naga()
        .arg(&src)
        .arg(&out)
        .arg("--spirv-val")
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(out.exists());
}

#[test]
fn spirv_opt_hook_when_available() {
    if !tool_on_path("spirv-opt") {
        eprintln!("skipping spirv_opt_hook_when_available: spirv-opt not on PATH");
        return;
    }
    let dir = std::env::temp_dir().join("naga_cli_p5_opt");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let out = dir.join("s.spv");
    let r = naga()
        .arg(&src)
        .arg(&out)
        .arg("--spirv-opt")
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    // Still valid SPIR-V after optimization.
    assert_eq!(
        &std::fs::read(&out).unwrap()[0..4],
        &[0x03, 0x02, 0x23, 0x07]
    );
}

#[test]
fn dxc_hook_when_available() {
    if !tool_on_path("dxc") {
        eprintln!("skipping dxc_hook_when_available: dxc not on PATH");
        return;
    }
    let dir = std::env::temp_dir().join("naga_cli_p5_dxc");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let out = dir.join("s.hlsl");
    let r = naga()
        .arg(&src)
        .arg(&out)
        .args(["--dxc", "--shader-model", "60"])
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(dir.join("s.main.dxil").exists());
}

#[test]
fn spirv_val_without_spv_output_errors() {
    let dir = std::env::temp_dir().join("naga_cli_p5_noout");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    // No .spv output path → --spirv-val should error (not silently no-op).
    let r = naga().arg(&src).arg("--spirv-val").output().unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr)
        .to_lowercase()
        .contains("spir"));
}

#[test]
fn spirv_opt_without_spv_output_errors() {
    let dir = std::env::temp_dir().join("naga_cli_p5_noopt");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let r = naga().arg(&src).arg("--spirv-opt").output().unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr)
        .to_lowercase()
        .contains("spir"));
}

#[test]
fn dxc_without_hlsl_output_errors() {
    let dir = std::env::temp_dir().join("naga_cli_p5_nodxc");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let r = naga().arg(&src).arg("--dxc").output().unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr)
        .to_lowercase()
        .contains("hlsl"));
}

#[test]
fn bulk_validate_json_is_rejected() {
    let dir = std::env::temp_dir().join("naga_cli_p6_bulkjson");
    std::fs::create_dir_all(&dir).unwrap();
    let a = dir.join("a.wgsl");
    std::fs::write(&a, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let out = naga()
        .args(["--bulk-validate", "--format", "json"])
        .arg(&a)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr)
            .to_lowercase()
            .contains("bulk"),
        "expected a clear bulk+json error, got: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn json_debug_symbols_warning_is_a_diagnostic() {
    // `-g` with non-human-readable (bincode) input triggers the advisory warning.
    // First produce a .bin module, then feed it back with -g in json mode.
    let dir = std::env::temp_dir().join("naga_cli_p6_gwarn");
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("s.wgsl");
    std::fs::write(&src, "@compute @workgroup_size(1) fn main() {}").unwrap();
    let bin = dir.join("s.bin");
    let mk = naga().arg(&src).arg(&bin).output().unwrap();
    assert!(
        mk.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&mk.stderr)
    );

    let out = naga()
        .arg(&bin)
        .args(["--format", "json", "-g"])
        .output()
        .unwrap();
    // Producing a .bin re-import with -g: validation still succeeds → success true,
    // but a warning diagnostic about -g on non-human-readable input is present.
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let diags = v["diagnostics"].as_array().unwrap();
    assert!(
        diags.iter().any(|d| {
            d["severity"] == "warning"
                && d["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains("--generate-debug-symbols")
        }),
        "expected a --generate-debug-symbols warning diagnostic in json mode, got: {}",
        String::from_utf8_lossy(&out.stdout)
    );
}

#[test]
fn readme_config_file_example() {
    let dir = std::env::temp_dir().join("naga_cli_readme_cfg");
    std::fs::create_dir_all(&dir).unwrap();
    let src = write_tmp("naga_cli_readme_cfg", "triangle.wgsl", TRIANGLE_WGSL);
    let cfg = write_tmp("naga_cli_readme_cfg", "options.json", SAMPLE_CONFIG_JSON);
    let out = dir.join("tri.spv");
    let r = naga()
        .arg(&src)
        .arg(&out)
        .arg("--config")
        .arg(&cfg)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert_eq!(
        &std::fs::read(&out).unwrap()[0..4],
        &[0x03, 0x02, 0x23, 0x07]
    );
}

#[test]
fn readme_json_reflection_example() {
    let src = write_tmp("naga_cli_readme_json", "triangle.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .arg(&src)
        .args(["--format", "json"])
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(v["success"], true);
    let names: Vec<&str> = v["reflection"]["entryPoints"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["name"].as_str().unwrap())
        .collect();
    assert!(
        names.contains(&"vs_main") && names.contains(&"fs_main"),
        "names: {names:?}"
    );
    assert!(v["reflection"]["resources"]
        .as_array()
        .unwrap()
        .iter()
        .any(|res| res["name"] == "tint"));
}

// ── Phase 7 Task 2: per-flag translation-option coverage ──────────────────────

/// A WGSL shader with a pipeline-overridable constant used in output.
const OVERRIDE_WGSL: &str = r#"
override k: f32 = 1.0;
@fragment fn main() -> @location(0) vec4<f32> {
    return vec4<f32>(k, 0.0, 0.0, 1.0);
}
"#;

/// A WGSL fragment that uses `enable f16;` — capability-gated in naga.
/// Without the `f16` capability the WGSL parser refuses the `enable` directive.
const F16_WGSL: &str = r#"
enable f16;
@fragment fn main() -> @location(0) vec4<f16> { return vec4<f16>(1.0h, 0.0h, 0.0h, 1.0h); }
"#;

/// A GLSL fragment that branches on a preprocessor define.
const IFDEF_GLSL: &str = r#"
#version 450
layout(location=0) out vec4 color;
void main() {
#ifdef FOO
    color = vec4(1.0, 0.0, 0.0, 1.0);
#else
    color = vec4(0.0, 1.0, 0.0, 1.0);
#endif
}
"#;

/// A WGSL shader with a storage buffer array — exercises bounds-check policy flags.
const BOUNDS_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> arr: array<f32>;
@fragment fn main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let idx = u32(pos.x);
    return vec4<f32>(arr[idx], 0.0, 0.0, 1.0);
}
"#;

#[test]
fn override_value_applied() {
    // Effect observable in MSL: `constant float k = 1.0;` vs `constant float k = 5.0;`
    let src = write_tmp("naga_cli_p7t2_ovr", "override.wgsl", OVERRIDE_WGSL);
    let dir = src.parent().unwrap();
    let out_default = dir.join("no_override.metal");
    let out_overridden = dir.join("with_override.metal");

    let r1 = naga().arg(&src).arg(&out_default).output().unwrap();
    assert!(
        r1.status.success(),
        "no-override: {}",
        String::from_utf8_lossy(&r1.stderr)
    );

    let r2 = naga()
        .arg("--override")
        .arg("k=5.0")
        .arg(&src)
        .arg(&out_overridden)
        .output()
        .unwrap();
    assert!(
        r2.status.success(),
        "with-override: {}",
        String::from_utf8_lossy(&r2.stderr)
    );

    let default_msl = std::fs::read_to_string(&out_default).unwrap();
    let overridden_msl = std::fs::read_to_string(&out_overridden).unwrap();

    // The overridden constant value must change in MSL output.
    assert!(
        default_msl.contains("k = 1.0"),
        "expected k=1.0 in default MSL:\n{default_msl}"
    );
    assert!(
        overridden_msl.contains("k = 5.0"),
        "expected k=5.0 in overridden MSL:\n{overridden_msl}"
    );
    assert_ne!(
        default_msl, overridden_msl,
        "MSL outputs should differ after override"
    );
}

#[test]
fn capabilities_restrict_rejects() {
    // `enable f16;` requires the f16 capability; `--capabilities none` must reject it.
    let src = write_tmp("naga_cli_p7t2_caps", "f16.wgsl", F16_WGSL);

    let ok = naga().arg(&src).output().unwrap();
    assert!(
        ok.status.success(),
        "f16 with default caps should succeed: {}",
        String::from_utf8_lossy(&ok.stderr)
    );

    let fail = naga()
        .arg("--capabilities")
        .arg("none")
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        !fail.status.success(),
        "f16 with --capabilities none should fail"
    );
    let stderr = String::from_utf8_lossy(&fail.stderr);
    // naga reports "unsupported enable-extension" or similar
    assert!(
        stderr.contains("f16") || stderr.contains("extension") || stderr.contains("unsupported"),
        "expected capability error mentioning f16/extension, got: {stderr}"
    );
}

#[test]
fn keep_coordinate_space_changes_output() {
    // A vertex shader writing @builtin(position) — naga normally inserts a Y-flip.
    // --keep-coordinate-space suppresses it, so the SPIR-V binaries must differ.
    let src = write_tmp("naga_cli_p7t2_kcs", "tri.wgsl", TRIANGLE_WGSL);
    let dir = src.parent().unwrap();
    let out_normal = dir.join("normal.spv");
    let out_kept = dir.join("kept.spv");

    let r1 = naga()
        .arg("--entry-point")
        .arg("vs_main")
        .arg(&src)
        .arg(&out_normal)
        .output()
        .unwrap();
    assert!(
        r1.status.success(),
        "normal: {}",
        String::from_utf8_lossy(&r1.stderr)
    );

    let r2 = naga()
        .arg("--entry-point")
        .arg("vs_main")
        .arg("--keep-coordinate-space")
        .arg(&src)
        .arg(&out_kept)
        .output()
        .unwrap();
    assert!(
        r2.status.success(),
        "kept: {}",
        String::from_utf8_lossy(&r2.stderr)
    );

    let normal = std::fs::read(&out_normal).unwrap();
    let kept = std::fs::read(&out_kept).unwrap();
    assert_ne!(
        normal, kept,
        "--keep-coordinate-space should change SPIR-V (coordinate flip toggled)"
    );
}

#[test]
fn dot_cfg_only_changes_output() {
    // --dot-cfg-only produces a smaller DOT with only control-flow nodes, no expression nodes.
    let src = write_tmp("naga_cli_p7t2_dot", "tri.wgsl", TRIANGLE_WGSL);
    let dir = src.parent().unwrap();
    let out_full = dir.join("full.dot");
    let out_cfg = dir.join("cfg.dot");

    let r1 = naga().arg(&src).arg(&out_full).output().unwrap();
    assert!(
        r1.status.success(),
        "full dot: {}",
        String::from_utf8_lossy(&r1.stderr)
    );

    let r2 = naga()
        .arg("--dot-cfg-only")
        .arg(&src)
        .arg(&out_cfg)
        .output()
        .unwrap();
    assert!(
        r2.status.success(),
        "cfg dot: {}",
        String::from_utf8_lossy(&r2.stderr)
    );

    let full = std::fs::read_to_string(&out_full).unwrap();
    let cfg = std::fs::read_to_string(&out_cfg).unwrap();

    // CFG-only strips expression nodes (labels contain "Literal", "Load", etc.)
    assert!(
        full.contains("Literal") || full.contains("Load"),
        "full DOT should contain expression nodes"
    );
    assert!(
        !cfg.contains("Literal") && !cfg.contains("Load"),
        "cfg-only DOT must not contain expression nodes"
    );
    assert_ne!(full, cfg, "--dot-cfg-only should change DOT output");
}

#[test]
fn before_compaction_writes_file() {
    // --compact --before-compaction <file> must write the pre-compaction IR to <file>.
    let src = write_tmp("naga_cli_p7t2_bc", "tri.wgsl", TRIANGLE_WGSL);
    let dir = src.parent().unwrap();
    let pre = dir.join("pre.txt");
    let out = dir.join("out.spv");

    // --before-compaction implies --compact; no explicit --compact needed.
    let r = naga()
        .arg("--before-compaction")
        .arg(&pre)
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "before-compaction: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    assert!(pre.exists(), "--before-compaction file was not written");
    let content = std::fs::read(&pre).unwrap();
    assert!(!content.is_empty(), "--before-compaction file is empty");
}

#[test]
fn unknown_entry_point_errors() {
    let src = write_tmp("naga_cli_p7t2_ep", "tri.wgsl", TRIANGLE_WGSL);
    let dir = src.parent().unwrap();
    let out = dir.join("bogus.spv");

    let r = naga()
        .arg("--entry-point")
        .arg("bogus")
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(!r.status.success(), "--entry-point bogus should fail");
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(
        stderr.contains("bogus") || stderr.contains("entry"),
        "expected error mentioning entry point, got: {stderr}"
    );
}

#[test]
fn entry_point_selects() {
    // A real entry point name succeeds.
    let src = write_tmp("naga_cli_p7t2_epsel", "tri.wgsl", TRIANGLE_WGSL);
    let dir = src.parent().unwrap();
    let out = dir.join("fs.spv");

    let r = naga()
        .arg("--entry-point")
        .arg("fs_main")
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "entry-point fs_main: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    // Produced valid SPIR-V.
    let bytes = std::fs::read(&out).unwrap();
    assert_eq!(
        &bytes[0..4],
        &[0x03, 0x02, 0x23, 0x07],
        "expected SPIR-V magic"
    );
}

#[test]
fn glsl_version_sets_glsl_version() {
    // --glsl-version es300 → #version 300 es; --profile (alias) core330 → #version 330 core
    let src = write_tmp("naga_cli_p7t2_prof", "tri.wgsl", TRIANGLE_WGSL);
    let dir = src.parent().unwrap();

    let out_es = dir.join("es300.frag");
    let r1 = naga()
        .arg("--entry-point")
        .arg("fs_main")
        .arg("--glsl-version")
        .arg("es300")
        .arg(&src)
        .arg(&out_es)
        .output()
        .unwrap();
    assert!(
        r1.status.success(),
        "es300: {}",
        String::from_utf8_lossy(&r1.stderr)
    );
    let es_text = std::fs::read_to_string(&out_es).unwrap();
    assert!(
        es_text.contains("#version 300 es"),
        "expected '#version 300 es' in output, got:\n{es_text}"
    );

    let out_core = dir.join("core330.frag");
    let r2 = naga()
        .arg("--entry-point")
        .arg("fs_main")
        .arg("--profile")
        .arg("core330")
        .arg(&src)
        .arg(&out_core)
        .output()
        .unwrap();
    assert!(
        r2.status.success(),
        "core330: {}",
        String::from_utf8_lossy(&r2.stderr)
    );
    let core_text = std::fs::read_to_string(&out_core).unwrap();
    assert!(
        core_text.contains("#version 330 core"),
        "expected '#version 330 core' in output, got:\n{core_text}"
    );
}

#[test]
fn metal_version_in_output() {
    // --metal-version 2.0 → MSL header comment reads "// language: metal2.0"
    let src = write_tmp("naga_cli_p7t2_mv", "tri.wgsl", TRIANGLE_WGSL);
    let dir = src.parent().unwrap();
    let out = dir.join("v20.metal");

    let r = naga()
        .arg("--metal-version")
        .arg("2.0")
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "metal-version 2.0: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    let text = std::fs::read_to_string(&out).unwrap();
    assert!(
        text.contains("metal2.0"),
        "expected 'metal2.0' in MSL header comment, got:\n{text}"
    );
}

#[test]
fn shader_model_affects_hlsl() {
    // --shader-model 60 is accepted and produces valid HLSL with register binding.
    let src = write_tmp("naga_cli_p7t2_sm", "tri.wgsl", TRIANGLE_WGSL);
    let dir = src.parent().unwrap();
    let out = dir.join("sm60.hlsl");

    let r = naga()
        .arg("--shader-model")
        .arg("60")
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "shader-model 60: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    let text = std::fs::read_to_string(&out).unwrap();
    assert!(
        text.contains("register(") || text.contains("cbuffer"),
        "expected HLSL register/cbuffer declaration, got:\n{text}"
    );
}

#[test]
fn defines_affect_glsl() {
    // A GLSL fragment using #ifdef FOO: compiling with -D FOO=1 vs without must produce
    // different SPIR-V (different constant color values in the IR).
    let src = write_tmp("naga_cli_p7t2_def", "ifdef.frag", IFDEF_GLSL);
    let dir = src.parent().unwrap();
    let out_no_def = dir.join("no_def.spv");
    let out_with_def = dir.join("with_def.spv");

    let r1 = naga()
        .args(["--input-kind", "glsl", "--shader-stage", "frag"])
        .arg(&src)
        .arg(&out_no_def)
        .output()
        .unwrap();
    assert!(
        r1.status.success(),
        "without define: {}",
        String::from_utf8_lossy(&r1.stderr)
    );

    let r2 = naga()
        .args(["--input-kind", "glsl", "--shader-stage", "frag"])
        .arg("-D")
        .arg("FOO=1")
        .arg(&src)
        .arg(&out_with_def)
        .output()
        .unwrap();
    assert!(
        r2.status.success(),
        "with define: {}",
        String::from_utf8_lossy(&r2.stderr)
    );

    let no_def_spv = std::fs::read(&out_no_def).unwrap();
    let with_def_spv = std::fs::read(&out_with_def).unwrap();
    assert_ne!(
        no_def_spv, with_def_spv,
        "-D FOO=1 should change SPIR-V output (different branch taken in #ifdef)"
    );
}

#[test]
fn bounds_check_policies_accepted() {
    // All three policy flags parse and compile successfully (kebab-case values).
    let src = write_tmp("naga_cli_p7t2_bcp", "bounds.wgsl", BOUNDS_WGSL);
    let dir = src.parent().unwrap();
    let out = dir.join("bounds.spv");

    let r = naga()
        .arg("--index-bounds-check-policy")
        .arg("restrict")
        .arg("--buffer-bounds-check-policy")
        .arg("read-zero-skip-write")
        .arg("--image-load-bounds-check-policy")
        .arg("unchecked")
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "all three bounds-check policies should be accepted: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    // Produced valid SPIR-V.
    let bytes = std::fs::read(&out).unwrap();
    assert_eq!(
        &bytes[0..4],
        &[0x03, 0x02, 0x23, 0x07],
        "expected SPIR-V magic"
    );
}

#[test]
fn input_kind_overrides_extension() {
    // WGSL content in a file named "weird.txt" with --input-kind wgsl → validates successfully.
    let src = write_tmp("naga_cli_p7t2_ik", "weird.txt", TRIANGLE_WGSL);

    let r = naga()
        .arg("--input-kind")
        .arg("wgsl")
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "--input-kind wgsl on .txt file should succeed: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert!(
        String::from_utf8_lossy(&r.stdout).contains("Validation successful"),
        "expected 'Validation successful', got: {}",
        String::from_utf8_lossy(&r.stdout)
    );
}

#[test]
fn block_ctx_dir_accepted() {
    // --spv-in-block-ctx-dir <dir> on a SPIR-V input → success and dumps block-ctx files into dir.
    let spv_src = write_tmp("naga_cli_p7t2_bcd", "tri.wgsl", TRIANGLE_WGSL);
    let dir = spv_src.parent().unwrap();
    let spv = dir.join("tri.spv");

    // Produce a SPIR-V file first.
    let r_spv = naga().arg(&spv_src).arg(&spv).output().unwrap();
    assert!(
        r_spv.status.success(),
        "wgsl→spv: {}",
        String::from_utf8_lossy(&r_spv.stderr)
    );

    let bctx_dir = dir.join("bctx");
    std::fs::create_dir_all(&bctx_dir).unwrap();

    let r = naga()
        .arg("--spv-in-block-ctx-dir")
        .arg(&bctx_dir)
        .arg(&spv)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "--spv-in-block-ctx-dir should succeed: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    // naga dumps one file per entry point: block_ctx.<Stage>-<name>.txt
    let dumps: Vec<_> = std::fs::read_dir(&bctx_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("block_ctx"))
        .collect();
    assert!(
        !dumps.is_empty(),
        "--spv-in-block-ctx-dir should write block_ctx.*.txt files into {:?}",
        bctx_dir
    );
}

// ── Phase 7 Task 4: diagnostic converter coverage + reflection depth ──────────

#[test]
fn glsl_stage_mismatch_is_json_warning() {
    // TRIANGLE_WGSL has fs_main (Fragment). Writing to .vert implies Vertex stage.
    // With --entry-point fs_main, naga detects Fragment != Vertex and emits a warning.
    let src = write_tmp("naga_cli_p7t4_mismatch", "tri.wgsl", TRIANGLE_WGSL);
    let dir = src.parent().unwrap().to_path_buf();
    let out = dir.join("out.vert");

    let r = naga()
        .arg("--entry-point")
        .arg("fs_main")
        .arg("--format")
        .arg("json")
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();

    // The command may succeed (output is still written) or fail; either way the JSON
    // must carry the stage-mismatch warning in its diagnostics array.
    let stdout = String::from_utf8_lossy(&r.stdout);
    let v: serde_json::Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("stdout must be JSON, got: {stdout}\nerr: {e}"));

    let diags = v["diagnostics"]
        .as_array()
        .unwrap_or_else(|| panic!("JSON must have a 'diagnostics' array; got: {v}"));

    assert!(
        diags.iter().any(|d| {
            d["severity"] == "warning"
                && d["message"]
                    .as_str()
                    .unwrap_or("")
                    .to_lowercase()
                    .contains("stage")
        }),
        "expected a 'stage' warning diagnostic from glsl stage mismatch; diagnostics: {diags:?}"
    );
}

/// WGSL with a pipeline-overridable constant, a uniform binding, and a storage binding.
/// All three reflection categories are exercised by one shader.
const RICH_REFLECTION_WGSL: &str = r#"
override scale: f32 = 1.0;
@group(0) @binding(0) var<uniform> u: vec4<f32>;
@group(0) @binding(1) var<storage, read> s: array<f32>;
@fragment fn main() -> @location(0) vec4<f32> {
    return u * scale + vec4<f32>(s[0], 0.0, 0.0, 0.0);
}
"#;

#[test]
fn json_reflection_reports_overrides_and_resources() {
    let src = write_tmp("naga_cli_p7t4_refl", "rich.wgsl", RICH_REFLECTION_WGSL);

    let r = naga()
        .arg(&src)
        .args(["--format", "json"])
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    let v: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(v["success"], true);

    // Override 'scale' must be listed.
    let overrides = v["reflection"]["overrides"].as_array().unwrap();
    assert!(
        overrides.iter().any(|o| o["name"] == "scale"),
        "expected 'scale' in reflection.overrides; got: {overrides:?}"
    );

    // Both bound resources (group=0, binding=0 and group=0, binding=1) must appear.
    let resources = v["reflection"]["resources"].as_array().unwrap();
    assert!(
        resources
            .iter()
            .any(|r| r["binding"]["group"] == 0 && r["binding"]["binding"] == 0),
        "expected resource at group=0,binding=0; got: {resources:?}"
    );
    assert!(
        resources
            .iter()
            .any(|r| r["binding"]["group"] == 0 && r["binding"]["binding"] == 1),
        "expected resource at group=0,binding=1; got: {resources:?}"
    );
}

// ── Language-version flags: exhaustive value lists ───────────────────────────

fn version_flag_run(args: &[&str], out_name: &str) -> (std::process::Output, std::path::PathBuf) {
    let src = write_tmp("naga_cli_version_flags", "tri.wgsl", TRIANGLE_WGSL);
    let out = src.parent().unwrap().join(out_name);
    let r = naga().args(args).arg(&src).arg(&out).output().unwrap();
    (r, out)
}

#[test]
fn glsl_version_rejects_unsupported_versions() {
    for bad in ["es330", "core999", "corefoo", "es"] {
        let (r, _) = version_flag_run(
            &["--entry-point", "fs_main", "--glsl-version", bad],
            "x.frag",
        );
        if bad == "es" {
            assert!(r.status.success(), "`es` alias should be accepted");
            continue;
        }
        assert!(
            !r.status.success(),
            "--glsl-version {bad} should be rejected"
        );
        assert!(
            String::from_utf8_lossy(&r.stderr).contains("invalid value"),
            "{bad}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
}

#[test]
fn glsl_version_webgl() {
    let (r, out) = version_flag_run(
        &["--entry-point", "fs_main", "--glsl-version", "webgl"],
        "webgl.frag",
    );
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let text = std::fs::read_to_string(out).unwrap();
    assert!(text.contains("#version 300 es"), "{text}");
}

#[test]
fn hlsl_shader_model_accepts_6_9_and_rejects_unknown() {
    let (r, _) = version_flag_run(&["--hlsl-shader-model", "69"], "sm69.hlsl");
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (r, _) = version_flag_run(&["--hlsl-shader-model", "6.8"], "sm68.hlsl");
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let (r, _) = version_flag_run(&["--hlsl-shader-model", "70"], "sm70.hlsl");
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("invalid value"));
}

#[test]
fn metal_and_spirv_versions_validated_at_parse_time() {
    let (r, _) = version_flag_run(&["--metal-version", "9.9"], "x.metal");
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("invalid value"));
    let (r, _) = version_flag_run(&["--spirv-version", "2.0"], "x.spv");
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("invalid value"));
    let (r, _) = version_flag_run(&["--spirv-version", "1.6"], "x.spv");
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
}

#[test]
fn block_ctx_dir_hidden_from_help() {
    let help = String::from_utf8(naga().arg("--help").output().unwrap().stdout).unwrap();
    assert!(!help.contains("block-ctx-dir"), "{help}");
}

// ── Colors ───────────────────────────────────────────────────────────────────

const INVALID_WGSL: &str = "fn f() { let x: i32 = ; }";

#[test]
fn color_always_colors_errors() {
    let src = write_tmp("naga_cli_color", "bad.wgsl", INVALID_WGSL);
    let r = naga()
        .args(["--color", "always"])
        .arg(&src)
        .output()
        .unwrap();
    assert!(!r.status.success());
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(stderr.contains("\x1b["), "expected ANSI escapes: {stderr}");
    assert!(stderr.contains("Could not parse WGSL"), "{stderr}");
}

#[test]
fn color_auto_and_never_do_not_color_pipes() {
    let src = write_tmp("naga_cli_color", "bad.wgsl", INVALID_WGSL);
    for args in [&[][..], &["--color", "never"][..], &["--color=never"][..]] {
        let r = naga().args(args).arg(&src).output().unwrap();
        assert!(!r.status.success());
        let stderr = String::from_utf8_lossy(&r.stderr);
        assert!(
            !stderr.contains('\x1b'),
            "{args:?}: unexpected ANSI escapes: {stderr}"
        );
        assert!(stderr.starts_with("error: "), "{stderr}");
    }
}

#[test]
fn color_always_colors_validation_errors_and_warnings() {
    let src = write_tmp(
        "naga_cli_color",
        "invalid.wgsl",
        "@fragment fn main() -> f32 { return 0.0; }",
    );
    let r = naga()
        .args(["--color", "always"])
        .arg(&src)
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&r.stderr).contains("\x1b["));

    let spv = src.parent().unwrap().join("tri_color.spv");
    let tri = write_tmp("naga_cli_color", "tri.wgsl", TRIANGLE_WGSL);
    assert!(naga().arg(&tri).arg(&spv).status().unwrap().success());
    let r = naga()
        .args(["--color", "always", "-g"])
        .arg(&spv)
        .arg(src.parent().unwrap().join("tri_color.wgsl"))
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(
        stderr.contains("\x1b[") && stderr.contains("warning"),
        "{stderr}"
    );
}

#[test]
fn color_is_allowed_with_config() {
    let src = write_tmp("naga_cli_color", "tri.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .args(["--color", "never", "--config-json", "{}"])
        .arg(&src)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
}

#[test]
fn help_has_no_ansi_when_piped() {
    let out = naga().arg("--help").output().unwrap();
    assert!(!String::from_utf8_lossy(&out.stdout).contains('\x1b'));
    let out = naga()
        .args(["--color", "always", "--help"])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains("\x1b["));
}

// ── Tool paths and stdout hooks ──────────────────────────────────────────────

#[test]
fn tool_path_overrides_path_lookup() {
    let src = write_tmp("naga_cli_tool_path", "tri.wgsl", TRIANGLE_WGSL);
    let out = src.parent().unwrap().join("tri.spv");
    let r = naga()
        .args(["--spirv-val", "--spirv-val-path", "/nonexistent/spirv-val"])
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(!r.status.success());
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(stderr.contains("/nonexistent/spirv-val"), "{stderr}");
}

#[test]
fn tool_path_requires_hook_flag() {
    let src = write_tmp("naga_cli_tool_path", "tri.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .args(["--dxc-path", "/usr/bin/dxc"])
        .arg(&src)
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("--dxc"));
}

#[test]
fn tool_path_config_keys() {
    if !tool_on_path("spirv-val") {
        eprintln!("skipping tool_path_config_keys: spirv-val not on PATH");
        return;
    }
    let tool = which::which("spirv-val").unwrap();
    let src = write_tmp("naga_cli_tool_path", "tri.wgsl", TRIANGLE_WGSL);
    let out = src.parent().unwrap().join("tri_cfg.spv");
    let cfg = serde_json::json!({ "spirv_val": true, "spirv_val_path": tool }).to_string();
    let r = naga()
        .args(["--config-json", &cfg])
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let cfg =
        serde_json::json!({ "spirv_val": true, "spirv_val_path": "/nonexistent/x" }).to_string();
    let r = naga()
        .args(["--config-json", &cfg])
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(!r.status.success());
}

#[test]
fn spirv_hooks_with_stdout_output() {
    for (tool, flag) in [("spirv-val", "--spirv-val"), ("spirv-opt", "--spirv-opt")] {
        if !tool_on_path(tool) {
            eprintln!("skipping spirv_hooks_with_stdout_output for {tool}: not on PATH");
            continue;
        }
        let src = write_tmp("naga_cli_stdout_hooks", "tri.wgsl", TRIANGLE_WGSL);
        let r = naga()
            .arg(&src)
            .args(["-", "--output-kind", "spv", flag])
            .output()
            .unwrap();
        assert!(
            r.status.success(),
            "{flag}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
        assert_eq!(&r.stdout[0..4], &[0x03, 0x02, 0x23, 0x07], "{flag}");
    }
}

#[test]
fn dxc_with_stdout_writes_dxil() {
    if !tool_on_path("dxc") {
        eprintln!("skipping dxc_with_stdout_writes_dxil: dxc not on PATH");
        return;
    }
    let src = write_tmp("naga_cli_stdout_hooks", "tri.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .arg(&src)
        .args([
            "-",
            "--output-kind",
            "hlsl",
            "--dxc",
            "--entry-point",
            "fs_main",
        ])
        .args(["--hlsl-shader-model", "60"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(
        &r.stdout[0..4],
        b"DXBC",
        "expected a DXIL container on stdout"
    );
}

#[test]
fn dxc_with_entry_point_compiles_only_that_entry() {
    if !tool_on_path("dxc") {
        eprintln!("skipping dxc_with_entry_point_compiles_only_that_entry: dxc not on PATH");
        return;
    }
    let src = write_tmp("naga_cli_dxc_ep", "tri.wgsl", TRIANGLE_WGSL);
    let dir = src.parent().unwrap();
    let out = dir.join("only_fs.hlsl");
    let r = naga()
        .args([
            "--dxc",
            "--entry-point",
            "fs_main",
            "--hlsl-shader-model",
            "60",
        ])
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(dir.join("only_fs.fs_main.dxil").exists());
    assert!(!dir.join("only_fs.vs_main.dxil").exists());
}

// ── --json-out ───────────────────────────────────────────────────────────────

#[test]
fn json_out_writes_report_file_and_shader_to_stdout() {
    let src = write_tmp("naga_cli_json_out", "tri.wgsl", TRIANGLE_WGSL);
    let report = src.parent().unwrap().join("report.json");
    let _ = std::fs::remove_file(&report);
    let r = naga()
        .arg(&src)
        .args(["-", "--output-kind", "wgsl", "--json-out"])
        .arg(&report)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(String::from_utf8_lossy(&r.stdout).contains("fn vs_main"));
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(v["success"], true);
    assert!(v["reflection"]["entryPoints"].is_array());
}

#[test]
fn json_out_reports_failure() {
    let src = write_tmp("naga_cli_json_out", "bad.wgsl", INVALID_WGSL);
    let report = src.parent().unwrap().join("bad.json");
    let r = naga()
        .arg(&src)
        .arg("--json-out")
        .arg(&report)
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(r.stdout.is_empty(), "JSON must not go to stdout");
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(v["success"], false);
    assert_eq!(v["diagnostics"][0]["severity"], "error");
}

#[test]
fn json_out_config_key() {
    let src = write_tmp("naga_cli_json_out", "tri.wgsl", TRIANGLE_WGSL);
    let report = src.parent().unwrap().join("cfg.json");
    let cfg = serde_json::json!({ "json_out": report }).to_string();
    let r = naga()
        .args(["--config-json", &cfg])
        .arg(&src)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(report.exists());
}

// ── Backend options ──────────────────────────────────────────────────────────

fn translate(name: &str, wgsl: &str, out_name: &str, args: &[&str]) -> String {
    let src = write_tmp("naga_cli_backend_opts", name, wgsl);
    let out = src.parent().unwrap().join(out_name);
    let r = naga().args(args).arg(&src).arg(&out).output().unwrap();
    assert!(
        r.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    std::fs::read_to_string(out).unwrap()
}

#[test]
fn entry_point_filters_hlsl_and_msl() {
    let hlsl = translate(
        "tri.wgsl",
        TRIANGLE_WGSL,
        "ep.hlsl",
        &["--entry-point", "fs_main"],
    );
    assert!(
        hlsl.contains("fs_main") && !hlsl.contains("vs_main"),
        "{hlsl}"
    );
    let all = translate("tri.wgsl", TRIANGLE_WGSL, "all.hlsl", &[]);
    assert!(all.contains("fs_main") && all.contains("vs_main"));
    let msl = translate(
        "tri.wgsl",
        TRIANGLE_WGSL,
        "ep.metal",
        &["--entry-point", "fs_main"],
    );
    assert!(msl.contains("fs_main") && !msl.contains("vs_main"), "{msl}");
}

#[test]
fn msl_force_point_size() {
    let without = translate("tri.wgsl", TRIANGLE_WGSL, "nops.metal", &[]);
    assert!(!without.contains("point_size"));
    let with = translate(
        "tri.wgsl",
        TRIANGLE_WGSL,
        "ps.metal",
        &["--msl-force-point-size"],
    );
    assert!(with.contains("point_size"), "{with}");
    let cfg = r#"{"msl_pipeline": {"allow_and_force_point_size": true}}"#;
    let with_cfg = translate(
        "tri.wgsl",
        TRIANGLE_WGSL,
        "pscfg.metal",
        &["--config-json", cfg],
    );
    assert!(with_cfg.contains("point_size"), "{with_cfg}");
}

#[test]
fn msl_pipeline_config_vertex_pulling() {
    let wgsl = r#"
@vertex fn vs_main(@location(0) p: vec4<f32>) -> @builtin(position) vec4<f32> { return p; }
"#;
    let cfg = r#"{"msl_pipeline": {
        "vertex_pulling_transform": true,
        "vertex_buffer_mappings": [{
            "id": 0, "stride": 16, "step_mode": "ByVertex",
            "attributes": [{"offset": 0, "shader_location": 0, "format": "float32x4"}]
        }]
    }}"#;
    let pulled = translate("vp.wgsl", wgsl, "vp.metal", &["--config-json", cfg]);
    let plain = translate("vp.wgsl", wgsl, "plain.metal", &[]);
    assert_ne!(pulled, plain);
    assert!(!pulled.contains("[[stage_in]]"), "{pulled}");
}

#[test]
fn glsl_multiview() {
    let wgsl = r#"
@vertex fn main(@builtin(view_index) v: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(v));
}
"#;
    let out = translate(
        "mv.wgsl",
        wgsl,
        "mv.vert",
        &["--glsl-version", "webgl", "--glsl-multiview", "2"],
    );
    assert!(out.contains("num_views = 2"), "{out}");
    let out = translate("mv.wgsl", wgsl, "mvnone.vert", &["--glsl-version", "webgl"]);
    assert!(!out.contains("num_views"), "{out}");
    let cfg = r#"{"glsl_multiview": 2,
        "glsl_out": {"version": {"Embedded": {"version": 300, "is_webgl": true}}}}"#;
    let out = translate("mv.wgsl", wgsl, "mvcfg.vert", &["--config-json", cfg]);
    assert!(out.contains("num_views = 2"), "{out}");
}

#[test]
fn wgsl_explicit_types() {
    let wgsl = r#"
@group(0) @binding(0) var<storage, read_write> o: u32;
@compute @workgroup_size(1) fn main(@builtin(local_invocation_index) i: u32) { let x = i + 1u; o = x; }
"#;
    let out = translate("et.wgsl", wgsl, "et.out.wgsl", &["--wgsl-explicit-types"]);
    assert!(out.contains("let x: u32"), "{out}");
    let out = translate("et.wgsl", wgsl, "et2.wgsl", &[]);
    assert!(!out.contains("let x: u32"), "{out}");
    let out = translate(
        "et.wgsl",
        wgsl,
        "et3.wgsl",
        &["--config-json", r#"{"wgsl_explicit_types": true}"#],
    );
    assert!(out.contains("let x: u32"), "{out}");
}

/// A SPIR-V module declaring `Kernel`, a capability naga's SPIR-V frontend does not support.
fn spv_with_unknown_capability() -> std::path::PathBuf {
    let words: [u32; 10] = [
        0x0723_0203,    // magic
        0x0001_0000,    // version 1.0
        0,              // generator
        1,              // bound
        0,              // schema
        (2 << 16) | 17, // OpCapability
        1,              // Shader
        (2 << 16) | 17, // OpCapability
        6,              // Kernel
        (3 << 16) | 14, // OpMemoryModel (operands follow)
    ];
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend_from_slice(&0u32.to_le_bytes()); // Logical
    bytes.extend_from_slice(&1u32.to_le_bytes()); // GLSL450
    let dir = std::env::temp_dir().join("naga_cli_spv_strict");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("kernel.spv");
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn spv_in_strict_capabilities() {
    let spv = spv_with_unknown_capability();
    let r = naga().arg(&spv).output().unwrap();
    assert!(
        r.status.success(),
        "default should warn: {}",
        String::from_utf8_lossy(&r.stderr)
    );

    let r = naga()
        .arg("--spv-in-strict-capabilities")
        .arg(&spv)
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("unsupported capability"));

    // A config `spv_in` without `strict_capabilities` keeps naga-cli's permissive default.
    let r = naga()
        .args([
            "--config-json",
            r#"{"spv_in": {"adjust_coordinate_space": true}}"#,
        ])
        .arg(&spv)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));

    let r = naga()
        .args([
            "--config-json",
            r#"{"spv_in": {"strict_capabilities": true}}"#,
        ])
        .arg(&spv)
        .output()
        .unwrap();
    assert!(!r.status.success());
}

const SUBGROUP_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    buf[id.x] = subgroupAdd(buf[id.x]);
}
"#;

#[test]
fn subgroup_config_keys_restrict_validator() {
    let src = write_tmp("naga_cli_subgroup", "sg.wgsl", SUBGROUP_WGSL);
    assert!(naga().arg(&src).status().unwrap().success());

    let r = naga()
        .args(["--config-json", r#"{"subgroup_stages": "FRAGMENT"}"#])
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        !r.status.success(),
        "compute subgroup ops should be rejected"
    );

    let r = naga()
        .args(["--config-json", r#"{"subgroup_operations": "BALLOT"}"#])
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        !r.status.success(),
        "arithmetic subgroup ops should be rejected"
    );
}

#[test]
fn compaction_revalidation_keeps_subgroup_settings() {
    let src = write_tmp("naga_cli_subgroup", "sg.wgsl", SUBGROUP_WGSL);
    let out = src.parent().unwrap().join("sg.wgsl.out.wgsl");
    let r = naga()
        .arg("--compact")
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
}

#[test]
fn spv_out_capabilities_in_schema_and_config() {
    let schema =
        String::from_utf8(naga().arg("--print-config-schema").output().unwrap().stdout).unwrap();
    let v: serde_json::Value = serde_json::from_str(&schema).unwrap();
    let found = v["$defs"]
        .as_object()
        .unwrap()
        .values()
        .any(|def| def["properties"]["capabilities"]["items"]["type"] == "string");
    assert!(found, "spv_out.capabilities missing from schema");

    let src = write_tmp("naga_cli_spv_caps", "tri.wgsl", TRIANGLE_WGSL);
    let out = src.parent().unwrap().join("caps.spv");
    let r = naga()
        .args([
            "--config-json",
            r#"{"spv_out": {"capabilities": ["Shader"]}}"#,
        ])
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
}

// ── Reflection snapshots ──────────────────────────────────────────────────────

/// Compare `naga <fixture> --format json` against `snapshots/reflection-<name>.json`.
///
/// Set `NAGA_CLI_BLESS=1` to rewrite the snapshot instead.
fn check_reflection_snapshot(name: &str) {
    let manifest = env!("CARGO_MANIFEST_DIR");
    let input = format!("{manifest}/tests/in/reflection/{name}.wgsl");
    let snapshot = format!("{manifest}/tests/snapshots/reflection-{name}.json");
    let out = naga()
        .arg(&input)
        .args(["--format", "json"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{name}: {}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let actual = String::from_utf8(out.stdout).unwrap();
    if std::env::var_os("NAGA_CLI_BLESS").is_some() {
        std::fs::write(&snapshot, &actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&snapshot).unwrap_or_default();
    assert_eq!(
        norm(&actual),
        norm(&expected),
        "reflection for {name}.wgsl changed. If intentional, regenerate with:\n\
         NAGA_CLI_BLESS=1 cargo nextest run -p naga-cli reflection_snapshot"
    );
}

#[test]
fn reflection_snapshot_render() {
    check_reflection_snapshot("render");
}

#[test]
fn reflection_snapshot_compute() {
    check_reflection_snapshot("compute");
}

#[test]
fn reflection_snapshot_mesh() {
    check_reflection_snapshot("mesh");
}

#[test]
fn reflection_snapshot_bindings() {
    check_reflection_snapshot("bindings");
}

#[test]
fn output_schema_matches_snapshot() {
    let snapshot = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/snapshots/output-schema.json"
    );
    let out = naga().arg("--print-output-schema").output().unwrap();
    assert!(out.status.success());
    let actual = String::from_utf8(out.stdout).unwrap();
    if std::env::var_os("NAGA_CLI_BLESS").is_some() {
        std::fs::write(snapshot, &actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(snapshot).unwrap_or_default();
    assert_eq!(
        norm(&actual),
        norm(&expected),
        "--print-output-schema output changed. If intentional, regenerate with:\n\
         NAGA_CLI_BLESS=1 cargo nextest run -p naga-cli output_schema"
    );
}

// ── Remaining naga options ────────────────────────────────────────────────────

#[test]
fn hlsl_fragment_entry_point_drops_unread_vertex_outputs() {
    let src = write_tmp(
        "naga_cli_hlsl_fep",
        "s.wgsl",
        "struct V { @builtin(position) p: vec4<f32>, @location(0) a: vec4<f32>, @location(1) b: vec4<f32> }
@vertex fn vs() -> V { return V(vec4(0.0), vec4(1.0), vec4(2.0)); }
@fragment fn fs(@location(0) a: vec4<f32>) -> @location(0) vec4<f32> { return a; }",
    );
    let hlsl = |extra: &[&str]| {
        let r = naga()
            .arg(&src)
            .args(["-", "--output-kind", "hlsl", "--entry-point", "vs"])
            .args(extra)
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        String::from_utf8(r.stdout).unwrap()
    };
    // The user struct keeps `b`, but the entry point's output struct drops it.
    assert_eq!(hlsl(&[]).matches("LOC1").count(), 2);
    assert_eq!(
        hlsl(&["--hlsl-fragment-entry-point", "fs"])
            .matches("LOC1")
            .count(),
        1
    );

    let r = naga()
        .arg(&src)
        .args([
            "-",
            "--output-kind",
            "hlsl",
            "--hlsl-fragment-entry-point",
            "nope",
        ])
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("no fragment entry point `nope`"));
}

const DOC_COMMENT_WGSL: &str = "/// Doubles the input.
fn double(x: f32) -> f32 { return x * 2.0; }
fn unused() {}
@compute @workgroup_size(1) fn main() { _ = double(1.0); }";

#[test]
fn wgsl_parse_doc_comments_keeps_them_in_the_ir() {
    let src = write_tmp("naga_cli_doc_comments", "s.wgsl", DOC_COMMENT_WGSL);
    let ir = |extra: &[&str]| {
        let r = naga()
            .arg(&src)
            .args(["-", "--output-kind", "txt"])
            .args(extra)
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        String::from_utf8(r.stdout).unwrap()
    };
    assert!(!ir(&[]).contains("Doubles the input"));
    assert!(ir(&["--wgsl-parse-doc-comments"]).contains("Doubles the input"));
}

#[test]
fn compact_keep_unused_keeps_unreachable_functions() {
    let src = write_tmp("naga_cli_keep_unused", "s.wgsl", DOC_COMMENT_WGSL);
    let wgsl = |extra: &[&str]| {
        let r = naga()
            .arg(&src)
            .args(["-", "--output-kind", "wgsl", "--compact"])
            .args(extra)
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        String::from_utf8(r.stdout).unwrap()
    };
    assert!(!wgsl(&[]).contains("fn unused"));
    assert!(wgsl(&["--compact-keep-unused"]).contains("fn unused"));
}

#[test]
fn msl_binding_array_length_map_config() {
    let src = write_tmp(
        "naga_cli_msl_length_map",
        "s.wgsl",
        "enable wgpu_binding_array;
struct Foo { far: array<i32> }
@group(0) @binding(0) var<storage, read> arr: binding_array<Foo>;
@compute @workgroup_size(1) fn main() { _ = arrayLength(&arr[0].far); }",
    );
    let msl = |config: &str| {
        let r = naga()
            .arg(&src)
            .arg("-")
            .args(["--config-json", config])
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        String::from_utf8(r.stdout).unwrap()
    };
    let base = r#""output_kind": "metal", "msl": { "lang_version": [3, 0] }"#;
    assert!(msl(&format!("{{ {base} }}")).contains("[1];"));
    let mapped = msl(&format!(
        r#"{{ {base}, "msl_pipeline": {{ "binding_array_length_map": [
            {{ "resource_binding": {{ "group": 0, "binding": 0 }}, "count": 10 }}
        ] }} }}"#
    ));
    assert!(mapped.contains("[10];"), "{mapped}");
}

// ── --metallib ────────────────────────────────────────────────────────────────

/// True if the Metal toolchain is installed (tests skip when absent).
fn have_metal() -> bool {
    let found = Command::new("xcrun")
        .args(["-sdk", "macosx", "-f", "metal"])
        .output()
        .is_ok_and(|o| o.status.success());
    if !found {
        eprintln!("skipping: the Metal toolchain (xcrun metal) is not installed");
    }
    found
}

#[test]
fn metallib_file_output() {
    if !have_metal() {
        return;
    }
    let src = write_tmp("naga_cli_metallib", "s.wgsl", TRIANGLE_WGSL);
    let out = src.with_file_name("s.metal");
    let r = naga()
        .arg(&src)
        .arg(&out)
        .arg("--metallib")
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(out.exists());
    let lib = std::fs::read(out.with_extension("metallib")).unwrap();
    assert_eq!(&lib[..4], b"MTLB");
}

#[test]
fn metallib_stdout_output() {
    if !have_metal() {
        return;
    }
    let src = write_tmp("naga_cli_metallib_stdout", "s.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .arg(&src)
        .args([
            "-",
            "--output-kind",
            "metal",
            "--metallib",
            "--metal-version",
            "2.4",
        ])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(&r.stdout[..4], b"MTLB");
}

#[test]
fn metallib_requires_metal_output() {
    let src = write_tmp("naga_cli_metallib_no_msl", "s.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .arg(&src)
        .arg(src.with_file_name("s.spv"))
        .arg("--metallib")
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("--metallib requires an MSL"));
}

#[test]
fn xcrun_path_requires_metallib() {
    let src = write_tmp("naga_cli_xcrun_path", "s.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .arg(&src)
        .arg(src.with_file_name("s.metal"))
        .args(["--xcrun-path", "/nonexistent/xcrun"])
        .output()
        .unwrap();
    assert!(!r.status.success());
}

#[test]
fn spirv_val_uses_the_output_spirv_version() {
    if !tool_on_path("spirv-val") {
        eprintln!("skipping: spirv-val not on PATH");
        return;
    }
    let src = write_tmp("naga_cli_spirv_val_16", "s.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .arg(&src)
        .arg(src.with_file_name("s.spv"))
        .args(["--spirv-version", "1.6", "--spirv-val"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
}

// ── SPIR-V assembly ──────────────────────────────────────────────────────────

/// A compute shader as SPIR-V 1.3 assembly.
const COMPUTE_SPVASM: &str = "; SPIR-V
; Version: 1.3
; Generator: hand-written
; Bound: 5
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main \"main\"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%main = OpFunction %void None %fn
%entry = OpLabel
OpReturn
OpFunctionEnd
";

#[test]
fn spvasm_output_is_disassembled_spirv() {
    let src = write_tmp("naga_cli_spvasm_out", "s.wgsl", TRIANGLE_WGSL);
    let out = src.with_file_name("s.spvasm");
    let r = naga()
        .arg(&src)
        .arg(&out)
        .args(["--spirv-version", "1.3"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let text = std::fs::read_to_string(&out).unwrap();
    assert!(text.starts_with("; SPIR-V\n; Version: 1.3\n"), "{text}");
    assert!(text.contains("OpEntryPoint Vertex"), "{text}");
    assert!(text.contains("OpEntryPoint Fragment"), "{text}");
}

#[test]
fn spvasm_output_to_stdout() {
    let src = write_tmp("naga_cli_spvasm_stdout", "s.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .arg(&src)
        .args(["-", "--output-kind", "spvasm"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(String::from_utf8_lossy(&r.stdout).starts_with("; SPIR-V\n"));
}

#[test]
fn spirv_hooks_accept_spvasm_output() {
    if !tool_on_path("spirv-val") {
        eprintln!("skipping: spirv-val not on PATH");
        return;
    }
    let src = write_tmp("naga_cli_spvasm_val", "s.wgsl", TRIANGLE_WGSL);
    let r = naga()
        .arg(&src)
        .arg(src.with_file_name("s.spvasm"))
        .arg("--spirv-val")
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
}

#[test]
fn spvasm_input_round_trips() {
    if !tool_on_path("spirv-as") {
        eprintln!("skipping: spirv-as not on PATH");
        return;
    }
    let src = write_tmp("naga_cli_spvasm_round_trip", "s.wgsl", TRIANGLE_WGSL);
    let asm = src.with_file_name("s.spvasm");
    let back = src.with_file_name("back.wgsl");
    let r = naga().arg(&src).arg(&asm).output().unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let r = naga().arg(&asm).arg(&back).output().unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let wgsl = std::fs::read_to_string(&back).unwrap();
    assert!(wgsl.contains("fn vs_main("), "{wgsl}");
    assert!(wgsl.contains("fn fs_main("), "{wgsl}");
}

#[test]
fn spvasm_input_from_stdin() {
    if !tool_on_path("spirv-as") {
        eprintln!("skipping: spirv-as not on PATH");
        return;
    }
    let src = write_tmp("naga_cli_spvasm_stdin", "c.spvasm", COMPUTE_SPVASM);
    let r = naga()
        .args(["-", "--input-kind", "spvasm"])
        .arg(src.with_file_name("c.txt"))
        .stdin(std::fs::File::open(&src).unwrap())
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let ir = std::fs::read_to_string(src.with_file_name("c.txt")).unwrap();
    assert!(ir.contains("name: \"main\""), "{ir}");
}

#[test]
fn spvasm_input_errors_are_reported() {
    if !tool_on_path("spirv-as") {
        eprintln!("skipping: spirv-as not on PATH");
        return;
    }
    let src = write_tmp("naga_cli_spvasm_bad", "bad.spvasm", "OpCapability Bogus\n");
    let r = naga().arg(&src).output().unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("spirv-as failed"));

    let r = naga()
        .arg(&src)
        .args(["--format", "json"])
        .output()
        .unwrap();
    assert!(!r.status.success());
    let json: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(json["success"], false);
    let message = json["diagnostics"][0]["message"].as_str().unwrap();
    assert!(message.contains("spirv-as failed"), "{message}");
}

#[test]
fn spirv_as_path_overrides_path_lookup() {
    let src = write_tmp("naga_cli_spirv_as_path", "c.spvasm", COMPUTE_SPVASM);
    let r = naga()
        .arg(&src)
        .args(["--spirv-as-path", "/nonexistent/spirv-as"])
        .output()
        .unwrap();
    assert!(!r.status.success());
    let stderr = String::from_utf8_lossy(&r.stderr);
    assert!(stderr.contains("/nonexistent/spirv-as"), "{stderr}");
}

// ── Statically linked tools ──────────────────────────────────────────────────

/// Run naga with a PATH that cannot contain SPIRV-Tools or DXC.
#[cfg(any(feature = "static-dxc", feature = "static-spirv-tools"))]
fn naga_without_tools_on_path() -> Command {
    let mut cmd = naga();
    cmd.env("PATH", "/nonexistent");
    cmd
}

#[cfg(feature = "static-spirv-tools")]
#[test]
fn static_spirv_tools_need_no_executables() {
    let src = write_tmp("naga_cli_static_spirv_tools", "s.wgsl", TRIANGLE_WGSL);
    let out = src.with_file_name("s.spv");
    let r = naga_without_tools_on_path()
        .arg(&src)
        .arg(&out)
        .args(["--spirv-version", "1.6", "--spirv-opt", "--spirv-val"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(
        &std::fs::read(&out).unwrap()[0..4],
        &[0x03, 0x02, 0x23, 0x07]
    );
}

#[cfg(feature = "static-dxc")]
#[test]
fn static_dxc_compiles_every_entry_point() {
    let src = write_tmp("naga_cli_static_dxc", "s.wgsl", TRIANGLE_WGSL);
    let out = src.with_file_name("s.hlsl");
    let r = naga_without_tools_on_path()
        .arg(&src)
        .arg(&out)
        .args(["--dxc", "--hlsl-shader-model", "60"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    for name in ["vs_main", "fs_main"] {
        let dxil = std::fs::read(out.with_extension(format!("{name}.dxil"))).unwrap();
        assert_eq!(&dxil[..4], b"DXBC");
    }
}

#[cfg(feature = "static-dxc")]
#[test]
fn static_dxc_rejects_unsupported_shader_models() {
    let src = write_tmp("naga_cli_static_dxc_sm", "s.wgsl", TRIANGLE_WGSL);
    let r = naga_without_tools_on_path()
        .arg(&src)
        .arg(src.with_file_name("s.hlsl"))
        .arg("--dxc")
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("supports shader models 6.0 to 6.7"));
}

#[cfg(feature = "static-spirv-tools")]
#[test]
fn static_spirv_tools_assemble_spvasm() {
    let src = write_tmp("naga_cli_static_spirv_as", "c.spvasm", COMPUTE_SPVASM);
    let out = src.with_file_name("c.spv");
    let r = naga_without_tools_on_path()
        .arg(&src)
        .arg(&out)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));

    let bad = write_tmp(
        "naga_cli_static_spirv_as",
        "bad.spvasm",
        "OpCapability Bogus\n",
    );
    let r = naga_without_tools_on_path().arg(&bad).output().unwrap();
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("spirv-as failed"));
}
