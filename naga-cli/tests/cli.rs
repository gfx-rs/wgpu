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

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn trycmd_cases() {
    trycmd::TestCases::new()
        .register_bin("naga", std::path::Path::new(env!("CARGO_BIN_EXE_naga")))
        .env("RUST_LOG", "warn")
        .case("tests/cmd/*.md")
        .case("tests/cmd/*.toml");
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
fn help_has_no_ansi_when_piped() {
    let out = naga().arg("--help").output().unwrap();
    assert!(!String::from_utf8_lossy(&out.stdout).contains('\x1b'));
    let out = naga()
        .args(["--color", "always", "--help"])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains("\x1b["));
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

/// Run naga with a PATH that cannot contain SPIRV-Tools or DXC.
#[cfg(any(static_dxc, static_spirv_tools))]
fn naga_without_tools_on_path() -> Command {
    let mut cmd = naga();
    cmd.env("PATH", "/nonexistent");
    cmd
}

#[cfg(static_spirv_tools)]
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

#[cfg(static_dxc)]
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

#[cfg(static_dxc)]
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

#[cfg(static_spirv_tools)]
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
