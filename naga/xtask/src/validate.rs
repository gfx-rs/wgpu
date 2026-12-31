use std::{
    collections::BTreeSet,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::Stdio,
};

use anyhow::{bail, Context};

use crate::{
    cli::{ValidateHlslCommand, ValidateSubcommand},
    fs::open_file,
    path::join_path,
    process::{which, EasyCommand},
};

type Job = Box<dyn FnOnce() -> anyhow::Result<()> + Send + std::panic::UnwindSafe + 'static>;

pub(crate) fn validate(cmd: ValidateSubcommand) -> anyhow::Result<()> {
    let mut jobs = vec![];
    collect_validation_jobs(&mut jobs, cmd)?;

    let progress_bar = indicatif::ProgressBar::new(jobs.len() as u64);

    let (tx_results, rx_results) = std::sync::mpsc::channel();
    let enqueuing_thread = std::thread::spawn(move || -> anyhow::Result<()> {
        for job in jobs {
            let tx_results = tx_results.clone();
            crate::jobserver::start_job_thread(move || {
                let result = match std::panic::catch_unwind(job) {
                    Ok(result) => result,
                    Err(payload) => Err(match payload.downcast_ref::<&str>() {
                        Some(message) => {
                            anyhow::anyhow!("Validation job thread panicked: {message}")
                        }
                        None => anyhow::anyhow!("Validation job thread panicked"),
                    }),
                };
                tx_results.send(result).unwrap();
            })?;
        }
        Ok(())
    });

    let mut all_good = true;
    for result in rx_results {
        if let Err(error) = result {
            all_good = false;
            progress_bar.suspend(|| {
                log::error!("{error:#}");
            });
        }
        progress_bar.inc(1);
    }

    progress_bar.finish_and_clear();

    anyhow::ensure!(
        all_good,
        "failed to validate one or more files, see above output for more details"
    );

    if let Err(error) = enqueuing_thread.join().unwrap() {
        bail!("Error enqueuing jobs:\n{error:#}");
    }

    Ok(())
}

fn collect_validation_jobs(jobs: &mut Vec<Job>, cmd: ValidateSubcommand) -> anyhow::Result<()> {
    let snapshots_base_out = join_path(["tests", "out"]);
    match cmd {
        ValidateSubcommand::Spirv => {
            let spirv_as = "spirv-as";
            which(spirv_as)?;

            let spirv_val = "spirv-val";
            which(spirv_val)?;

            push_job_for_each_file(snapshots_base_out, "spv/*.spvasm", jobs, |path| {
                validate_spirv(&path, spirv_as, spirv_val)
            });
        }
        ValidateSubcommand::Metal => {
            let xcrun = "xcrun";
            which(xcrun)?;
            push_job_for_each_file(snapshots_base_out, "msl/*.metal", jobs, |path| {
                validate_metal(&path, xcrun)
            });
        }
        ValidateSubcommand::Glsl => {
            let glslang_validator = "glslangValidator";
            which(glslang_validator)?;
            let skipped_inputs = glsl_skipped_inputs()?;
            for (glob, type_arg) in [
                ("glsl/*.Vertex.glsl", "vert"),
                ("glsl/*.Fragment.glsl", "frag"),
                ("glsl/*.Compute.glsl", "comp"),
            ] {
                crate::glob::for_each_file(&snapshots_base_out, glob, |path_result| {
                    if let Ok(path) = &path_result {
                        if skipped_inputs.contains(glsl_output_input_name(path)) {
                            log::info!("skipping {path:?}: its input sets `glsl_skip_validation`");
                            return;
                        }
                    }
                    jobs.push(Box::new(move || {
                        validate_glsl(&path_result?, type_arg, glslang_validator)
                    }));
                });
            }
        }
        ValidateSubcommand::Dot => {
            let dot = "dot";
            which(dot)?;
            push_job_for_each_file(snapshots_base_out, "dot/*.dot", jobs, |path| {
                validate_dot(&path, dot)
            });
        }
        ValidateSubcommand::Wgsl => {
            let mut paths = vec![];
            crate::glob::for_each_file(snapshots_base_out, "wgsl/*.wgsl", |path_result| {
                try_push_job(jobs, |_| {
                    paths.push(path_result?.to_owned());
                    Ok(())
                })
            });
            // SPIR-V doesn't carry WGSL's uniformity guarantees.
            let (spv_paths, paths): (Vec<_>, Vec<_>) = paths.into_iter().partition(|path| {
                path.file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with("spv-"))
            });
            if !paths.is_empty() {
                jobs.push(Box::new(move || validate_wgsl(&paths, &[])));
            }
            if !spv_paths.is_empty() {
                // All `ValidationFlags` except `CONTROL_FLOW_UNIFORMITY`.
                jobs.push(Box::new(move || {
                    validate_wgsl(&spv_paths, &["--validate", "59"])
                }));
            }
        }
        ValidateSubcommand::Hlsl(cmd) => {
            let bin;
            let validator: fn(&Path, hlsl_snapshots::ConfigItem, &str) -> anyhow::Result<()>;
            match cmd {
                ValidateHlslCommand::Dxc => {
                    bin = "dxc";
                    which(bin)?;
                    validator = validate_hlsl_with_dxc;
                }
                ValidateHlslCommand::Fxc => {
                    bin = "fxc";
                    which(bin)?;
                    validator = validate_hlsl_with_fxc;
                }
            }

            crate::glob::for_each_file(snapshots_base_out, "hlsl/*.hlsl", |path_result| {
                try_push_job(jobs, |jobs| {
                    let path = path_result?;
                    push_job_for_each_hlsl_config_item(&path, bin, jobs, validator)?;
                    Ok(())
                })
            });
        }
        ValidateSubcommand::All => {
            for subcmd in ValidateSubcommand::all() {
                let should_validate = match &subcmd {
                    ValidateSubcommand::Wgsl
                    | ValidateSubcommand::Spirv
                    | ValidateSubcommand::Glsl
                    | ValidateSubcommand::Dot => true,
                    ValidateSubcommand::Metal => cfg!(target_vendor = "apple"),
                    // The FXC compiler is only available on Windows.
                    //
                    // The DXC compiler can be built and run on any platform,
                    // but they don't make Linux releases and it's not clear
                    // what Git commit actually works on Linux, so restrict
                    // that to Windows as well.
                    ValidateSubcommand::Hlsl(
                        ValidateHlslCommand::Dxc | ValidateHlslCommand::Fxc,
                    ) => cfg!(target_os = "windows"),
                    ValidateSubcommand::All => continue,
                };
                if should_validate {
                    collect_validation_jobs(jobs, subcmd)?;
                }
            }
        }
    };

    Ok(())
}

fn push_job_for_each_file(
    top_dir: impl AsRef<Path>,
    pattern: impl AsRef<Path>,
    jobs: &mut Vec<Job>,
    f: impl FnOnce(std::path::PathBuf) -> anyhow::Result<()>
        + Clone
        + Send
        + std::panic::UnwindSafe
        + 'static,
) {
    crate::glob::for_each_file(top_dir, pattern, move |path_result| {
        // Let each job closure stand on its own.
        let f = f.clone();
        jobs.push(Box::new(|| f(path_result?)));
    });
}

/// Call `f` to extend `jobs`, but if `f` itself fails, push a job that reports that.
fn try_push_job(jobs: &mut Vec<Job>, f: impl FnOnce(&mut Vec<Job>) -> anyhow::Result<()>) {
    if let Err(error) = f(jobs) {
        jobs.push(Box::new(|| Err(error)));
    }
}

fn validate_spirv(path: &Path, spirv_as: &str, spirv_val: &str) -> anyhow::Result<()> {
    let second_line = {
        let mut file = BufReader::new(open_file(path)?);
        let mut buf = String::new();
        file.read_line(&mut buf)
            .with_context(|| format!("failed to read first line from {path:?}"))?;
        buf.clear();
        file.read_line(&mut buf)
            .with_context(|| format!("failed to read second line from {path:?}"))?;
        buf
    };
    let expected_header_prefix = "; Version: ";
    let Some(version) = second_line
        .strip_prefix(expected_header_prefix)
        .map(str::trim)
    else {
        bail!("no {expected_header_prefix:?} header found in {path:?}");
    };

    // We pipe the snapshot into `spirv-as` instead of passing its path, so that we
    // can rewrite `NonSemantic.DebugPrintf` instructions on the way in.
    //
    // Our `.spvasm` snapshots are produced by rspirv's disassembler, which prints the
    // instruction operand of an `OpExtInst` for that set by its symbolic name:
    //
    //     %17 = OpExtInst %void %15 DebugPrintf %16 %12 %13 %14
    //
    // `spirv-as` doesn't accept that name:
    //
    //     error: Couldn't translate unknown extended instruction name 'DebugPrintf'
    //     to unsigned integer.
    //
    // SPIRV-Tools treats `NonSemantic.DebugPrintf` as an unknown non-semantic set, and
    // its assembler only accepts numeric instruction operands for such sets. (Its own
    // `spirv-dis` emits the numeric form for the same reason.) So we replace the name
    // with its instruction number, `1`, which is the only instruction in that set.
    let mut spirv_as_cmd = EasyCommand::new(spirv_as, |cmd| {
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .arg("--target-env")
            .arg(format!("spv{version}"))
            .args(["-o", "-", "-"])
    });
    let mut spirv_as_process = spirv_as_cmd
        .spawn()
        .with_context(|| format!("Failed to run {spirv_as_cmd}"))?;
    {
        let mut file = BufReader::new(open_file(path)?);
        let spirv_as_stdin = spirv_as_process.stdin.as_mut().unwrap();
        let mut line = String::new();
        loop {
            let bytes_read = file
                .read_line(&mut line)
                .with_context(|| format!("failed to read {path:?}"))?;
            if bytes_read == 0 {
                break;
            }

            if line.contains(" OpExtInst ") {
                let normalized_line = line.replace(" DebugPrintf ", " 1 ");
                spirv_as_stdin.write_all(normalized_line.as_bytes())?;
            } else {
                spirv_as_stdin.write_all(line.as_bytes())?;
            }

            line.clear();
        }
    }
    let assembled_spirv = spirv_as_process
        .wait_with_output()
        .with_context(|| format!("Failed to wait for {spirv_as_cmd}"))?;

    if !assembled_spirv.status.success() {
        bail!(
            "Failed to assemble {path:?} with {spirv_as_cmd}:\n{}",
            String::from_utf8_lossy(&assembled_spirv.stderr)
        );
    }

    let error_message = || {
        format!(
            "Failed to validate {path:?}.
Note: Labels and line numbers will not match the input file.
      Use this command to view the corresponding spvasm:
      '{spirv_as} --target-env spv{version} {} -o - | spirv-dis'\n",
            path.display(),
        )
    };
    let mut spirv_val_command = EasyCommand::new(spirv_val, |cmd| cmd.stdin(Stdio::piped()));
    let mut spirv_val_process = spirv_val_command
        .spawn()
        .with_context(|| format!("Failed to run {spirv_val_command}"))?;

    spirv_val_process
        .stdin
        .as_mut()
        .unwrap()
        .write_all(&assembled_spirv.stdout)?;

    let spirv_val_output = spirv_val_process
        .wait()
        .with_context(|| format!("Failed to wait for {spirv_val_command}"))?;

    if !spirv_val_output.success() {
        bail!("{}", error_message());
    }

    Ok(())
}

fn validate_metal(path: &Path, xcrun: &str) -> anyhow::Result<()> {
    let first_line = {
        let mut file = BufReader::new(open_file(path)?);
        let mut buf = String::new();
        file.read_line(&mut buf)
            .with_context(|| format!("failed to read header from {path:?}"))?;
        buf
    };
    let expected_header_prefix = "// language: ";
    let Some(language) = first_line.strip_prefix(expected_header_prefix) else {
        bail!("no {expected_header_prefix:?} header found in {path:?}");
    };
    let language = language.strip_suffix('\n').unwrap_or(language);
    let std_arg = if language.starts_with("metal1") || language.starts_with("metal2") {
        format!("-std=macos-{language}")
    } else {
        format!("-std={language}")
    };
    let warnings_as_errors = ["-Werror=constant-conversion"];
    EasyCommand::new(xcrun, |cmd| {
        cmd.args(["-sdk", "macosx", "metal", "-mmacosx-version-min=10.11"])
            .arg(std_arg)
            .args(warnings_as_errors)
            .args(["-x", "metal", &*path.to_string_lossy(), "-o", "/dev/null"])
    })
    .success()
}

/// Return the snapshot inputs whose parameter file sets `glsl_skip_validation`.
///
/// Each is named `{subdirectory}-{file stem}`, as their GLSL output files are.
fn glsl_skipped_inputs() -> anyhow::Result<BTreeSet<String>> {
    #[derive(Default, serde::Deserialize)]
    #[serde(default)]
    struct Parameters {
        glsl_skip_validation: bool,
    }

    let mut paths = vec![];
    crate::glob::for_each_file(join_path(["tests", "in"]), "*/*.toml", |path| {
        paths.push(path)
    });

    let mut skipped = BTreeSet::new();
    for path in paths {
        let path = path?;
        let string =
            std::fs::read_to_string(&path).with_context(|| format!("failed to read {path:?}"))?;
        let parameters: Parameters =
            toml::de::from_str(&string).with_context(|| format!("failed to parse {path:?}"))?;
        if parameters.glsl_skip_validation {
            let subdirectory = path.parent().and_then(Path::file_name).unwrap();
            let stem = path.file_stem().unwrap();
            skipped.insert(format!(
                "{}-{}",
                subdirectory.to_string_lossy(),
                stem.to_string_lossy()
            ));
        }
    }
    Ok(skipped)
}

/// Return the input name of a GLSL output file such as `wgsl-foo.main.Vertex.glsl`:
/// the file name without its entry point, stage and extension.
fn glsl_output_input_name(path: &Path) -> &str {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("");
    file_name.rsplitn(4, '.').last().unwrap_or(file_name)
}

fn validate_glsl(path: &Path, type_arg: &str, glslang_validator: &str) -> anyhow::Result<()> {
    EasyCommand::new(glslang_validator, |cmd| {
        cmd.args([&*path.to_string_lossy(), "-S"]).arg(type_arg)
    })
    .success()
}

fn validate_dot(path: &Path, dot: &str) -> anyhow::Result<()> {
    let file = open_file(path)?;
    EasyCommand::new(dot, |cmd| {
        cmd.stdin(Stdio::from(file)).stdout(Stdio::null())
    })
    .success()
}

fn validate_wgsl(paths: &[std::path::PathBuf], extra_args: &[&str]) -> anyhow::Result<()> {
    EasyCommand::new("cargo", |cmd| {
        cmd.args(["run", "-p", "naga-cli", "--", "--bulk-validate"])
            .args(extra_args)
            .args(paths)
    })
    .success()
}

fn push_job_for_each_hlsl_config_item(
    path: &Path,
    bin: &str,
    jobs: &mut Vec<Job>,
    validator: impl FnMut(&Path, hlsl_snapshots::ConfigItem, &str) -> anyhow::Result<()>
        + Clone
        + Send
        + std::panic::UnwindSafe
        + 'static,
) -> anyhow::Result<()> {
    let hlsl_snapshots::Config {
        vertex,
        fragment,
        compute,
        task,
        mesh,
    } = hlsl_snapshots::Config::from_path(path.with_extension("ron"))?;
    for shader in [vertex, fragment, compute, task, mesh]
        .into_iter()
        .flatten()
    {
        // Let each job closure stand on its own.
        let mut validator = validator.clone();
        let path = path.to_owned();
        let bin = bin.to_owned();
        jobs.push(Box::new(move || validator(&path, shader, &bin)));
    }
    Ok(())
}

fn validate_hlsl_with_dxc(
    file: &Path,
    config_item: hlsl_snapshots::ConfigItem,
    dxc: &str,
) -> anyhow::Result<()> {
    // Reference:
    // <https://github.com/microsoft/DirectXShaderCompiler/blob/6ee4074a4b43fa23bf5ad27e4f6cafc6b835e437/tools/clang/docs/UsingDxc.rst>.

    // Parse shader model version (e.g. "cs_6_2" -> major=6, minor=2)
    let mut parts = config_item.target_profile.split('_').skip(1);
    let major: u8 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let minor: u8 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);

    let mut args = vec![
        "-Wno-parentheses-equality",
        "-Zi",
        "-Qembed_debug",
        "-Od",
        "-HV",
        "2018",
    ];
    // -enable-16bit-types requires SM 6.2+
    if major > 6 || (major == 6 && minor >= 2) {
        args.push("-enable-16bit-types");
    }
    validate_hlsl(file, dxc, config_item, &args)
}

fn validate_hlsl_with_fxc(
    file: &Path,
    config_item: hlsl_snapshots::ConfigItem,
    fxc: &str,
) -> anyhow::Result<()> {
    let Some(Ok(shader_model_major_version)) = config_item
        .target_profile
        .split('_')
        .nth(1)
        .map(|segment| segment.parse::<u8>())
    else {
        bail!(
            "expected target profile of the form \
                 `{{model}}_{{major}}_{{minor}}`, found invalid target \
                 profile {:?} in file {}",
            config_item.target_profile,
            file.display()
        )
    };
    // NOTE: This isn't implemented by `fxc.exe`; see
    // <https://learn.microsoft.com/en-us/windows/win32/direct3dtools/dx-graphics-tools-fxc-syntax#profiles>.
    if shader_model_major_version < 6 {
        // Reference:
        // <https://learn.microsoft.com/en-us/windows/win32/direct3dtools/dx-graphics-tools-fxc-syntax>.
        validate_hlsl(file, fxc, config_item, &["-Zi", "-Od"])
    } else {
        log::debug!(
            "skipping config. item {config_item:?} because the \
             shader model major version is > 6"
        );
        Ok(())
    }
}

fn validate_hlsl(
    file: &Path,
    bin: &str,
    config_item: hlsl_snapshots::ConfigItem,
    params: &[&str],
) -> anyhow::Result<()> {
    let hlsl_snapshots::ConfigItem {
        entry_point,
        target_profile,
    } = config_item;
    EasyCommand::new(bin, |cmd| {
        cmd.arg(file)
            .arg("-T")
            .arg(&target_profile)
            .arg("-E")
            .arg(&entry_point)
            .args(params)
            .stdout(Stdio::null())
    })
    .success()
    .with_context(|| {
        format!(
            "failed to validate entry point {entry_point:?} with profile \
                 {target_profile:?}"
        )
    })
}
