//! Pure translation core: parse, validate, and emit output.

use crate::cli::{Args, InputKind, OutputFormat};
use crate::error::CliError;
use crate::hooks::Hooks;
use crate::output::{
    glsl_parse_errors_to_diagnostics, spv_error_to_diagnostic, validation_error_to_diagnostic,
    wgsl_parse_error_to_diagnostic, Diagnostic, JsonOutput,
};
use crate::params::Parameters;
use anyhow::{anyhow, Context as _};
use naga::compact::KeepUnused;
use std::fs;
use std::io::Read as _;
use std::path::Path;

pub struct Parsed {
    pub module: naga::Module,
    pub input_text: Option<String>,
    pub language: naga::back::spv::SourceLanguage,
}

/// Run the naga-cli pipeline.
///
/// Returns `Ok(true)` on success, `Ok(false)` when a handled failure has already
/// been emitted (JSON to stdout in json mode, or stderr diagnostics in text mode),
/// and `Err(e)` for hard/unexpected errors.
pub fn run(args: &Args, params: &mut Parameters) -> anyhow::Result<bool> {
    if params.bulk_validate {
        if params.format == OutputFormat::Json {
            return Err(anyhow!(
                "`--format json` is not supported with `--bulk-validate`"
            ));
        }
        // bulk_validate is text-only for v1; json mode rejected above.
        bulk_validate(&args.files, params)?;
        return Ok(true);
    }

    let is_json = params.format == OutputFormat::Json || params.json_out.is_some();

    let mut files = args.files.iter();

    let (input_path, input) = match files.next() {
        // `-` reads from stdin. There is no filename to infer the format from, so
        // --input-kind is required (and --shader-stage for GLSL).
        Some(path) if path == "-" => {
            if params.input_kind.is_none() {
                return Err(anyhow!(
                    "reading from stdin (`-`) requires --input-kind <wgsl|glsl|spv|spvasm|bin>"
                ));
            }
            let mut input = vec![];
            std::io::stdin().lock().read_to_end(&mut input)?;
            (Path::new("<stdin>"), input)
        }
        Some(path) => {
            let path = Path::new(path);
            (path, fs::read(path)?)
        }
        None => {
            return Err(CliError("No input file specified (use `-` to read from stdin)").into())
        }
    };

    let file_name = input_path.to_string_lossy().into_owned();

    // In JSON mode we collect diagnostics and a success flag instead of
    // short-circuiting on errors.
    let mut json_diagnostics: Vec<Diagnostic> = Vec::new();
    let mut json_reflection: Option<naga::reflect::ModuleReflection> = None;

    // --- Parse step ---
    // In JSON mode, parse_input_json returns typed parse failures as diagnostics.
    // In text mode, we propagate the anyhow error upward normally.
    let parsed = if is_json {
        match parse_input_json(input_path, input, params) {
            Ok(p) => Some(p),
            Err(diags) => {
                json_diagnostics.extend(diags);
                None
            }
        }
    } else {
        Some(parse_input(input_path, input, params)?)
    };

    // If parse failed in json mode, emit JSON and return.
    let Some(Parsed {
        mut module,
        input_text,
        language,
    }) = parsed
    else {
        let out = JsonOutput::new(false, json_diagnostics, None);
        emit_json(&out, params)?;
        return Ok(false);
    };

    // Include debugging information if requested.
    // We build a local copy of spv_out with debug_info set, so we can borrow
    // from input_text and file_name (which are locals) without requiring them
    // to outlive params (which may have a 'static lifetime parameter).
    let spv_out_with_debug: Option<naga::back::spv::Options<'_>>;
    if params.generate_debug_symbols {
        if let Some(ref input_text) = input_text {
            let mut opts = params.spv_out.clone();
            opts.flags.set(naga::back::spv::WriterFlags::DEBUG, true);
            opts.debug_info = Some(naga::back::spv::DebugInfo {
                source_code: input_text,
                file_name: &file_name,
                language,
            });
            spv_out_with_debug = Some(opts);
        } else {
            let msg = format!(
                "`--generate-debug-symbols` was passed, \
                       but input is not human-readable: {}",
                input_path.display()
            );
            if is_json {
                json_diagnostics.push(crate::output::Diagnostic {
                    severity: crate::output::Severity::Warning,
                    message: msg,
                    location: None,
                    labels: Vec::new(),
                    notes: Vec::new(),
                });
            } else {
                crate::error::warn(&msg);
            }
            spv_out_with_debug = None;
        }
    } else {
        spv_out_with_debug = None;
    }

    let output_paths = files;

    // Build hooks and pre-check: if a hook is requested, at least one output must have
    // a matching extension. This is a hard error in both text and json modes.
    let hooks = Hooks {
        spirv_val: params.spirv_val,
        spirv_opt: params.spirv_opt,
        dxc: params.dxc,
        metallib: params.metallib,
        spirv_val_path: params.spirv_val_path.clone(),
        spirv_opt_path: params.spirv_opt_path.clone(),
        dxc_path: params.dxc_path.clone(),
        xcrun_path: params.xcrun_path.clone(),
    };

    // Constraints on stdout (`-`) output.
    let writes_stdout = output_paths.clone().any(|p| p == "-");
    if writes_stdout && is_json && params.json_out.is_none() {
        return Err(anyhow!(
            "cannot write shader output to stdout (`-`) together with --format json \
             (both use stdout); pass --json-out <file> to write the JSON elsewhere"
        ));
    }

    if hooks.any() {
        let exts: Vec<String> = output_paths
            .clone()
            .filter_map(|p| resolve_output_ext(p, params.output_kind).ok())
            .collect();
        let has_spv = exts
            .iter()
            .any(|e| e == "spv" || e == "spirv" || e == "spvasm");
        if hooks.spirv_val && !has_spv {
            return Err(anyhow!(
                "--spirv-val requires a SPIR-V (.spv or .spvasm) output"
            ));
        }
        if hooks.spirv_opt && !has_spv {
            return Err(anyhow!(
                "--spirv-opt requires a SPIR-V (.spv or .spvasm) output"
            ));
        }
        if hooks.dxc && !exts.iter().any(|e| e == "hlsl") {
            return Err(anyhow!("--dxc requires an HLSL (.hlsl) output"));
        }
        if hooks.metallib && !exts.iter().any(|e| e == "metal") {
            return Err(anyhow!("--metallib requires an MSL (.metal) output"));
        }
        let hlsl_to_stdout =
            writes_stdout && params.output_kind.map(crate::cli::OutputKind::as_ext) == Some("hlsl");
        if hooks.dxc && hlsl_to_stdout && params.entry_point.is_none() {
            return Err(anyhow!(
                "--dxc with stdout (`-`) output requires --entry-point, since only one DXIL \
                 blob can be written to stdout"
            ));
        }
    }

    // Decide which capabilities our output formats can support.
    let validation_caps = output_paths
        .clone()
        .fold(params.capabilities, |caps, path| {
            use naga::valid::Capabilities as C;
            // Resolve `-` to its --output-kind extension so stdout output picks the same
            // capability set a file of that format would.
            let ext = resolve_output_ext(path, params.output_kind).ok();
            let allowed = match ext.as_deref() {
                Some("wgsl") => naga::back::wgsl::supported_capabilities(),
                Some("metal") => naga::back::msl::supported_capabilities(),
                Some("hlsl") => naga::back::hlsl::supported_capabilities(),
                Some("spv") | Some("spirv") | Some("spvasm") => {
                    naga::back::spv::supported_capabilities()
                }
                Some("glsl") | Some("frag") | Some("vert") | Some("comp") | Some("task")
                | Some("mesh") => naga::back::glsl::supported_capabilities(),
                _ => C::all() - C::TEXTURE_EXTERNAL,
            };
            caps & allowed
        });

    // Validate the IR before compaction.
    let info = match params.validator(validation_caps).validate(&module) {
        Ok(info) => Some(info),
        Err(error) => {
            if is_json {
                json_diagnostics.push(validation_error_to_diagnostic(
                    &error,
                    input_text.as_deref(),
                ));
            } else {
                // Validation failure is not fatal. Just report the error.
                if let Some(input) = &input_text {
                    let filename = input_path.file_name().and_then(std::ffi::OsStr::to_str);
                    error.emit_to_writer_with_path(
                        &mut crate::error::stderr(),
                        input,
                        filename.unwrap_or("input"),
                    );
                } else {
                    crate::error::print_err(&error);
                }
            }
            None
        }
    };

    // Compact the module, if requested.
    //
    // Note that when output is to a non-WGSL shader language, we will call
    // `process_overrides`, which does its own compaction even if it is not
    // explicitly requested on the command line.
    let info = if params.compact {
        // Compact only if validation succeeded. Otherwise, compaction may panic.
        if info.is_some() {
            // Write out the module state before compaction, if requested.
            // Tool hooks (dxc/spirv-opt/spirv-val) must NOT fire on this debug dump;
            // pass a no-op Hooks so only the real output paths invoke them.
            if let Some(ref before_compaction) = params.before_compaction {
                write_output(
                    &module,
                    &info,
                    params,
                    spv_out_with_debug.as_ref(),
                    before_compaction,
                    None,
                    &crate::hooks::Hooks::default(),
                    &mut Vec::new(),
                    is_json,
                )?;
            }

            naga::compact::compact(
                &mut module,
                if params.compact_keep_unused {
                    KeepUnused::Yes
                } else {
                    KeepUnused::No
                },
            );

            // Re-validate the IR after compaction.
            match params.validator(validation_caps).validate(&module) {
                Ok(info) => Some(info),
                Err(error) => {
                    if is_json {
                        json_diagnostics.push(validation_error_to_diagnostic(
                            &error,
                            input_text.as_deref(),
                        ));
                    } else {
                        eprintln!("Error validating compacted module:");
                        if let Some(input) = &input_text {
                            let filename = input_path.file_name().and_then(std::ffi::OsStr::to_str);
                            error.emit_to_writer_with_path(
                                &mut crate::error::stderr(),
                                input,
                                filename.unwrap_or("input"),
                            );
                        } else {
                            crate::error::print_err(&error);
                        }
                    }
                    None
                }
            }
        } else {
            if !is_json {
                eprintln!("Skipping compaction due to validation failure.");
            }
            None
        }
    } else {
        info
    };

    // Like a validation failure, this does not stop the output.
    let inlined_sizes = info.as_ref().map_or(Ok(()), |info| {
        check_inlined_sizes(&module, info, params.entry_point.as_deref())
    });
    if let Err(ref error) = inlined_sizes {
        if is_json {
            json_diagnostics.push(crate::output::Diagnostic {
                severity: crate::output::Severity::Error,
                message: format!("{error:#}"),
                location: None,
                labels: Vec::new(),
                notes: Vec::new(),
            });
        } else {
            eprintln!("{error:#}");
        }
    }

    // If no output was requested, report validation results and stop here.
    //
    // If the user asked for output, don't stop: some output formats (".txt",
    // ".dot", ".bin") can be generated even without a `ModuleInfo`.
    if output_paths.clone().next().is_none() {
        if is_json {
            let success = info.is_some() && inlined_sizes.is_ok();
            if let Some(ref info) = info {
                json_reflection = crate::output::reflect(&module, info);
            }
            let out = JsonOutput::new(success, json_diagnostics, json_reflection);
            emit_json(&out, params)?;
            return Ok(success);
        } else if info.is_some() && inlined_sizes.is_ok() {
            println!("Validation successful");
            return Ok(true);
        } else {
            return Ok(false);
        }
    }

    // There are output paths; run them.
    if let (true, Some(info)) = (is_json, info.as_ref()) {
        json_reflection = crate::output::reflect(&module, info);
    }

    for output_path in output_paths {
        if is_json {
            write_output(
                &module,
                &info,
                params,
                spv_out_with_debug.as_ref(),
                output_path,
                params.output_kind,
                &hooks,
                &mut json_diagnostics,
                true,
            )?;
        } else {
            write_output(
                &module,
                &info,
                params,
                spv_out_with_debug.as_ref(),
                output_path,
                params.output_kind,
                &hooks,
                &mut Vec::new(),
                false,
            )?;
        }
    }

    if is_json {
        let success = !json_diagnostics
            .iter()
            .any(|d| matches!(d.severity, crate::output::Severity::Error));
        let out = JsonOutput::new(success, json_diagnostics, json_reflection);
        emit_json(&out, params)?;
        return Ok(success);
    }

    Ok(true)
}

/// Write the JSON document to `--json-out`, or to stdout.
fn emit_json(out: &JsonOutput, params: &Parameters) -> anyhow::Result<()> {
    let text = serde_json::to_string_pretty(out)?;
    match params.json_out {
        Some(ref path) => fs::write(path, format!("{text}\n"))
            .with_context(|| format!("Failed to write --json-out file: {path}"))?,
        None => println!("{text}"),
    }
    Ok(())
}

fn parse_input(input_path: &Path, input: Vec<u8>, params: &Parameters) -> anyhow::Result<Parsed> {
    let input_kind = match params.input_kind {
        Some(kind) => kind,
        None => input_path
            .extension()
            .context("Input filename has no extension")?
            .to_str()
            .context("Input filename not valid unicode")?
            .parse::<InputKind>()
            .map_err(|e| anyhow!("Unable to determine --input-kind from filename: {e}"))?,
    };

    Ok(match input_kind {
        InputKind::Bin => Parsed {
            module: bincode::serde::decode_from_slice(&input, bincode::config::standard())?.0,
            input_text: None,
            language: naga::back::spv::SourceLanguage::Unknown,
        },
        InputKind::Spv => Parsed {
            module: naga::front::spv::parse_u8_slice(&input, &params.spv_in)?,
            input_text: None,
            language: naga::back::spv::SourceLanguage::Unknown,
        },
        InputKind::Spvasm => {
            let binary = crate::hooks::assemble_spirv(&input, &params.spirv_as_path)?;
            Parsed {
                module: naga::front::spv::parse_u8_slice(&binary, &params.spv_in)?,
                input_text: None,
                language: naga::back::spv::SourceLanguage::Unknown,
            }
        }
        InputKind::Wgsl => {
            let input = String::from_utf8(input)?;
            let options = naga::front::wgsl::Options {
                parse_doc_comments: params.wgsl_parse_doc_comments,
                capabilities: params.capabilities,
            };
            let mut frontend = naga::front::wgsl::Frontend::new_with_options(options);
            let result = frontend.parse(&input);
            match result {
                Ok(v) => Parsed {
                    module: v,
                    input_text: Some(input),
                    language: naga::back::spv::SourceLanguage::WGSL,
                },
                Err(ref e) => {
                    let path = input_path.display().to_string();
                    let rendered =
                        crate::error::render(|w| e.emit_to_writer_with_path(w, &input, &path));
                    return Err(anyhow!("Could not parse WGSL:\n{rendered}"));
                }
            }
        }
        InputKind::Glsl => {
            let shader_stage = match params.shader_stage {
                Some(stage) => stage.to_stage(),
                None => {
                    let file_stem = input_path
                        .file_stem()
                        .context("Unable to determine file stem from input filename.")?;
                    let inner_ext = Path::new(file_stem)
                        .extension()
                        .context("Unable to determine inner extension from input filename.")?
                        .to_str()
                        .context("Input filename not valid unicode")?;
                    match inner_ext {
                        "vert" => naga::ShaderStage::Vertex,
                        "frag" => naga::ShaderStage::Fragment,
                        "comp" => naga::ShaderStage::Compute,
                        other => return Err(anyhow!("Unknown GLSL stage extension: {other}")),
                    }
                }
            };
            let input = String::from_utf8(input)?;
            let mut parser = naga::front::glsl::Frontend::default();
            let module = parser
                .parse(
                    &naga::front::glsl::Options {
                        stage: shader_stage,
                        defines: params.defines.clone(),
                    },
                    &input,
                )
                .map_err(|error| {
                    let filename = input_path
                        .file_name()
                        .and_then(std::ffi::OsStr::to_str)
                        .unwrap_or("glsl");
                    let rendered = crate::error::render(|w| {
                        error.emit_to_writer_with_path(w, &input, filename)
                    });
                    anyhow!("Could not parse GLSL:\n{rendered}")
                })?;
            Parsed {
                module,
                input_text: Some(input),
                language: naga::back::spv::SourceLanguage::GLSL,
            }
        }
    })
}

/// JSON-mode variant of `parse_input`: on parse failure, returns structured
/// diagnostics instead of an anyhow error. Hard errors (I/O, UTF-8) that
/// are not parse failures are still returned as `anyhow::Error` by using
/// a nested result; we convert them to a single diagnostic message here.
fn parse_input_json(
    input_path: &Path,
    input: Vec<u8>,
    params: &Parameters,
) -> Result<Parsed, Vec<Diagnostic>> {
    let input_kind = match params.input_kind {
        Some(kind) => kind,
        None => {
            // Extension detection errors are hard errors; convert to a single diagnostic.
            let result: anyhow::Result<InputKind> = (|| {
                input_path
                    .extension()
                    .context("Input filename has no extension")?
                    .to_str()
                    .context("Input filename not valid unicode")?
                    .parse::<InputKind>()
                    .map_err(|e| anyhow!("Unable to determine --input-kind from filename: {e}"))
            })();
            match result {
                Ok(k) => k,
                Err(e) => {
                    return Err(vec![Diagnostic {
                        severity: crate::output::Severity::Error,
                        message: e.to_string(),
                        location: None,
                        labels: Vec::new(),
                        notes: Vec::new(),
                    }]);
                }
            }
        }
    };

    Ok(match input_kind {
        InputKind::Bin => {
            let module = bincode::serde::decode_from_slice(&input, bincode::config::standard())
                .map_err(|e| {
                    vec![Diagnostic {
                        severity: crate::output::Severity::Error,
                        message: e.to_string(),
                        location: None,
                        labels: Vec::new(),
                        notes: Vec::new(),
                    }]
                })?
                .0;
            Parsed {
                module,
                input_text: None,
                language: naga::back::spv::SourceLanguage::Unknown,
            }
        }
        InputKind::Spv | InputKind::Spvasm => {
            let binary = if input_kind == InputKind::Spvasm {
                crate::hooks::assemble_spirv(&input, &params.spirv_as_path).map_err(|e| {
                    vec![Diagnostic {
                        severity: crate::output::Severity::Error,
                        message: format!("{e:#}"),
                        location: None,
                        labels: Vec::new(),
                        notes: Vec::new(),
                    }]
                })?
            } else {
                input
            };
            let module = naga::front::spv::parse_u8_slice(&binary, &params.spv_in)
                .map_err(|e| vec![spv_error_to_diagnostic(&e)])?;
            Parsed {
                module,
                input_text: None,
                language: naga::back::spv::SourceLanguage::Unknown,
            }
        }
        InputKind::Wgsl => {
            let input = String::from_utf8(input).map_err(|e| {
                vec![Diagnostic {
                    severity: crate::output::Severity::Error,
                    message: e.to_string(),
                    location: None,
                    labels: Vec::new(),
                    notes: Vec::new(),
                }]
            })?;
            let options = naga::front::wgsl::Options {
                parse_doc_comments: params.wgsl_parse_doc_comments,
                capabilities: params.capabilities,
            };
            let mut frontend = naga::front::wgsl::Frontend::new_with_options(options);
            match frontend.parse(&input) {
                Ok(module) => Parsed {
                    module,
                    input_text: Some(input),
                    language: naga::back::spv::SourceLanguage::WGSL,
                },
                Err(ref e) => {
                    return Err(vec![wgsl_parse_error_to_diagnostic(e, &input)]);
                }
            }
        }
        InputKind::Glsl => {
            let shader_stage: Result<naga::ShaderStage, Vec<Diagnostic>> = match params.shader_stage
            {
                Some(stage) => Ok(stage.to_stage()),
                None => {
                    let result: anyhow::Result<naga::ShaderStage> = (|| {
                        let file_stem = input_path
                            .file_stem()
                            .context("Unable to determine file stem from input filename.")?;
                        let inner_ext = Path::new(file_stem)
                            .extension()
                            .context("Unable to determine inner extension from input filename.")?
                            .to_str()
                            .context("Input filename not valid unicode")?;
                        Ok(match inner_ext {
                            "vert" => naga::ShaderStage::Vertex,
                            "frag" => naga::ShaderStage::Fragment,
                            "comp" => naga::ShaderStage::Compute,
                            other => return Err(anyhow!("Unknown GLSL stage extension: {other}")),
                        })
                    })();
                    result.map_err(|e| {
                        vec![Diagnostic {
                            severity: crate::output::Severity::Error,
                            message: e.to_string(),
                            location: None,
                            labels: Vec::new(),
                            notes: Vec::new(),
                        }]
                    })
                }
            };
            let shader_stage = shader_stage?;
            let input = String::from_utf8(input).map_err(|e| {
                vec![Diagnostic {
                    severity: crate::output::Severity::Error,
                    message: e.to_string(),
                    location: None,
                    labels: Vec::new(),
                    notes: Vec::new(),
                }]
            })?;
            let mut parser = naga::front::glsl::Frontend::default();
            match parser.parse(
                &naga::front::glsl::Options {
                    stage: shader_stage,
                    defines: params.defines.clone(),
                },
                &input,
            ) {
                Ok(module) => Parsed {
                    module,
                    input_text: Some(input),
                    language: naga::back::spv::SourceLanguage::GLSL,
                },
                Err(ref errors) => {
                    return Err(glsl_parse_errors_to_diagnostics(errors, &input));
                }
            }
        }
    })
}

/// Resolve the format key (an output-file extension) for a given output target.
///
/// For stdout (`-`) there is no extension, so the format comes from `--output-kind`.
fn resolve_output_ext(
    output_path: &str,
    output_kind: Option<crate::cli::OutputKind>,
) -> anyhow::Result<String> {
    if output_path == "-" {
        output_kind
            .map(|k| k.as_ext().to_string())
            .ok_or_else(|| anyhow!("writing to stdout (`-`) requires --output-kind <format>"))
    } else {
        Path::new(output_path)
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_string)
            .ok_or_else(|| anyhow!("Output filename has no extension"))
    }
}

/// Write `bytes` either to stdout (when `to_stdout`) or to the file at `path`.
fn write_out(path: &str, to_stdout: bool, bytes: &[u8]) -> anyhow::Result<()> {
    if to_stdout {
        use std::io::Write as _;
        std::io::stdout().lock().write_all(bytes)?;
    } else {
        fs::write(path, bytes)?;
    }
    Ok(())
}

// TODO(refactor): bundle params/hooks/format/warnings into a WriteCtx<'_> struct
// to reduce argument count. Out of scope for this task per task-1-brief.
#[allow(clippy::too_many_arguments)]
fn write_output(
    module: &naga::Module,
    info: &Option<naga::valid::ModuleInfo>,
    params: &Parameters,
    spv_out_override: Option<&naga::back::spv::Options<'_>>,
    output_path: &str,
    output_kind: Option<crate::cli::OutputKind>,
    hooks: &Hooks,
    warnings: &mut Vec<crate::output::Diagnostic>,
    is_json: bool,
) -> anyhow::Result<()> {
    let entry_point = match params.entry_point.as_deref() {
        Some(name) => {
            let ep_index = module
                .entry_points
                .iter()
                .position(|ep| ep.name == *name)
                .ok_or_else(|| anyhow!("Unable to find the entry point: {name}"))?;
            Some((module.entry_points[ep_index].stage, name))
        }
        None => None,
    };

    // Output path `-` writes to stdout; its format comes from `--output-kind` since there
    // is no extension to infer from. Otherwise the format is the output-file extension.
    let to_stdout = output_path == "-";
    let ext = resolve_output_ext(output_path, output_kind)?;

    match ext.as_str() {
        "txt" => {
            use std::fmt::Write as _;

            let mut text = format!("{module:#?}\n");
            if let Some(ref info) = *info {
                write!(text, "\n{info:#?}\n")?;
            }
            write_out(output_path, to_stdout, text.as_bytes())?;
        }
        "bin" => {
            let bytes = bincode::serde::encode_to_vec(module, bincode::config::standard())?;
            write_out(output_path, to_stdout, &bytes)?;
        }
        "metal" => {
            use naga::back::msl;

            let mut options = params.msl.clone();
            options.bounds_check_policies = params.bounds_check_policies;

            let info = info.as_ref().ok_or(CliError(
                "Generating metal output requires validation to \
                 succeed, and it failed in a previous step",
            ))?;

            let (module, info) = naga::back::pipeline_constants::process_overrides(
                module,
                info,
                entry_point.filter(|_| params.compact),
                &params.overrides,
            )?;

            let pipeline_options = msl::PipelineOptions {
                entry_point: entry_point.map(|(stage, name)| (stage, name.to_owned())),
                allow_and_force_point_size: params.msl_pipeline.allow_and_force_point_size,
                vertex_pulling_transform: params.msl_pipeline.vertex_pulling_transform,
                vertex_buffer_mappings: params.msl_pipeline.vertex_buffer_mappings.clone(),
                binding_array_length_map: params
                    .msl_pipeline
                    .binding_array_length_map
                    .iter()
                    .map(|entry| (entry.resource_binding, entry.count))
                    .collect(),
            };
            let (msl, _) = msl::write_string(&module, &info, &options, &pipeline_options)?;
            if !hooks.metallib {
                write_out(output_path, to_stdout, msl.as_bytes())?;
            } else {
                // With stdout output the metallib replaces the MSL, as with --dxc.
                let metallib = hooks.compile_metallib(&msl, options.lang_version)?;
                if to_stdout {
                    write_out(output_path, true, &metallib)?;
                } else {
                    write_out(output_path, false, msl.as_bytes())?;
                    fs::write(Path::new(output_path).with_extension("metallib"), metallib)?;
                }
            }
        }
        ext @ ("spv" | "spirv" | "spvasm") => {
            use naga::back::spv;

            let pipeline_options = entry_point.map(|(shader_stage, name)| spv::PipelineOptions {
                entry_point: name.to_owned(),
                shader_stage,
            });

            let info = info.as_ref().ok_or(CliError(
                "Generating SPIR-V output requires validation to \
                 succeed, and it failed in a previous step",
            ))?;

            let (module, info) = naga::back::pipeline_constants::process_overrides(
                module,
                info,
                entry_point.filter(|_| params.compact),
                &params.overrides,
            )?;

            let spv_opts = spv_out_override.unwrap_or(&params.spv_out);
            let spv = spv::write_vec(&module, &info, spv_opts, pipeline_options.as_ref())?;
            let bytes = spv
                .iter()
                .fold(Vec::with_capacity(spv.len() * 4), |mut v, w| {
                    v.extend_from_slice(&w.to_le_bytes());
                    v
                });

            let bytes = hooks.process_spirv(bytes)?;
            if ext == "spvasm" {
                let words = bytes
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                    .collect();
                let text = crate::hooks::disassemble_spirv(words)?;
                write_out(output_path, to_stdout, text.as_bytes())?;
            } else {
                write_out(output_path, to_stdout, &bytes)?;
            }
        }
        stage @ ("vert" | "frag" | "comp") => {
            use naga::back::glsl;

            let file_ext_stage = match stage {
                "vert" => naga::ShaderStage::Vertex,
                "frag" => naga::ShaderStage::Fragment,
                "comp" => naga::ShaderStage::Compute,
                _ => unreachable!(), // exhaustive: guarded by outer match on "vert" | "frag" | "comp"
            };

            let (ep_stage, ep_name) = match entry_point {
                Some((stage, name)) => {
                    if stage != file_ext_stage {
                        let msg = format!(
                            "the shader stage `{stage:?}` of the selected entry point \
                                `{name}` in the input file does not match the shader stage \
                                implied by the file name",
                        );
                        if is_json {
                            warnings.push(crate::output::Diagnostic {
                                severity: crate::output::Severity::Warning,
                                message: msg,
                                location: None,
                                labels: Vec::new(),
                                notes: Vec::new(),
                            });
                        } else {
                            crate::error::warn(&msg);
                        }
                    }
                    (stage, name.to_string())
                }
                _ => (file_ext_stage, "main".to_string()),
            };

            let pipeline_options = glsl::PipelineOptions {
                entry_point: ep_name,
                shader_stage: ep_stage,
                multiview: params.glsl_multiview,
            };

            let info = info.as_ref().ok_or(CliError(
                "Generating glsl output requires validation to \
                 succeed, and it failed in a previous step",
            ))?;

            let (module, info) = naga::back::pipeline_constants::process_overrides(
                module,
                info,
                entry_point.filter(|_| params.compact),
                &params.overrides,
            )?;

            let mut buffer = String::new();
            let mut writer = glsl::Writer::new(
                &mut buffer,
                &params.glsl,
                &pipeline_options,
                params.bounds_check_policies,
            );
            writer.write(&module, &info)?;
            write_out(output_path, to_stdout, buffer.as_bytes())?;
        }
        "dot" => {
            use naga::back::dot;

            let output = dot::write(module, info.as_ref(), params.dot.clone())?;
            write_out(output_path, to_stdout, output.as_bytes())?;
        }
        "hlsl" => {
            use naga::back::hlsl;

            let info = info.as_ref().ok_or(CliError(
                "Generating hlsl output requires validation to \
                 succeed, and it failed in a previous step",
            ))?;

            let (module, info) = naga::back::pipeline_constants::process_overrides(
                module,
                info,
                entry_point.filter(|_| params.compact),
                &params.overrides,
            )?;

            let mut buffer = String::new();
            let pipeline_options = hlsl::PipelineOptions {
                entry_point: entry_point.map(|(stage, name)| (stage, name.to_owned())),
                multisampled: params.hlsl_multisampled,
            };
            let mut writer = hlsl::Writer::new(&mut buffer, &params.hlsl, &pipeline_options);
            let fragment_entry_point = match params.hlsl_fragment_entry_point.as_deref() {
                Some(name) => {
                    Some(hlsl::FragmentEntryPoint::new(&module, name).ok_or_else(|| {
                        anyhow!("--hlsl-fragment-entry-point: no fragment entry point `{name}`")
                    })?)
                }
                None => None,
            };
            let reflection = writer.write(&module, &info, fragment_entry_point.as_ref())?;
            // Drop the writer borrow on `buffer` before we consume it.
            drop(writer);
            if !hooks.dxc {
                write_out(output_path, to_stdout, buffer.as_bytes())?;
                return Ok(());
            }

            // `entry_point_names` lines up with the entry points the writer emitted: all of
            // them, or only the one selected by `--entry-point`.
            let written = module.entry_points.iter().filter(|ep| {
                entry_point.is_none_or(|(stage, name)| ep.stage == stage && ep.name == name)
            });
            let entries: Vec<(String, naga::ShaderStage)> = reflection
                .entry_point_names
                .iter()
                .zip(written)
                .filter_map(|(name_res, ep)| name_res.as_ref().ok().map(|n| (n.clone(), ep.stage)))
                .collect();
            if entries.is_empty() {
                return Err(anyhow!(
                    "--dxc: no entry points to compile in {output_path}"
                ));
            }
            let model = params.hlsl.shader_model;
            if to_stdout {
                // Only one entry point is written (checked by the caller); its DXIL goes to
                // stdout instead of the HLSL.
                let (name, stage) = &entries[0];
                let dxil = hooks.compile_dxil(&buffer, name, *stage, model)?;
                write_out(output_path, true, &dxil)?;
            } else {
                write_out(output_path, false, buffer.as_bytes())?;
                let hlsl_path = Path::new(output_path);
                for (name, stage) in &entries {
                    // Output: <hlsl_path stem>.<entry>.dxil next to the HLSL file.
                    let dxil = hooks.compile_dxil(&buffer, name, *stage, model)?;
                    fs::write(hlsl_path.with_extension(format!("{name}.dxil")), dxil)?;
                }
            }
        }
        "wgsl" => {
            use naga::back::wgsl;

            let wgsl = wgsl::write_string(
                module,
                info.as_ref().ok_or(CliError(
                    "Generating wgsl output requires validation to \
                     succeed, and it failed in a previous step",
                ))?,
                if params.wgsl_explicit_types {
                    wgsl::WriterFlags::EXPLICIT_TYPES
                } else {
                    wgsl::WriterFlags::empty()
                },
            )?;
            write_out(output_path, to_stdout, wgsl.as_bytes())?;
        }
        other => {
            crate::error::warn(&format!("Unknown output extension: {other}"));
        }
    }

    Ok(())
}

/// Checks the inlined size of `only`, or of each entry point if `only` is `None`.
/// The validator does not do this.
fn check_inlined_sizes(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    only: Option<&str>,
) -> anyhow::Result<()> {
    for (index, entry_point) in module.entry_points.iter().enumerate() {
        if only.is_some_and(|name| name != entry_point.name) {
            continue;
        }
        info.get_entry_point(index)
            .check_inlined_size()
            .with_context(|| format!("Entry point `{}`", entry_point.name))?;
    }
    Ok(())
}

fn bulk_validate(files: &[String], params: &Parameters) -> anyhow::Result<()> {
    let mut invalid = vec![];
    for input_path in files {
        let path = Path::new(&input_path);
        let input = fs::read(path)?;

        let Parsed {
            module,
            input_text,
            language: _,
        } = match parse_input(path, input, params) {
            Ok(parsed) => parsed,
            Err(error) => {
                invalid.push(input_path.clone());
                eprintln!("Error validating {input_path}:");
                eprintln!("{error}");
                continue;
            }
        };

        let mut validator = params.validator(params.capabilities);

        match validator.validate(&module) {
            Ok(info) => {
                if let Err(error) = check_inlined_sizes(&module, &info, None) {
                    invalid.push(input_path.clone());
                    eprintln!("Error validating {input_path}:");
                    eprintln!("{error:#}");
                }
            }
            Err(error) => {
                invalid.push(input_path.clone());
                eprintln!("Error validating {input_path}:");
                if let Some(input) = &input_text {
                    let filename = path.file_name().and_then(std::ffi::OsStr::to_str);
                    error.emit_to_writer_with_path(
                        &mut crate::error::stderr(),
                        input,
                        filename.unwrap_or("input"),
                    );
                } else {
                    crate::error::print_err(&error);
                }
            }
        }
    }

    if !invalid.is_empty() {
        use std::fmt::Write;
        let mut formatted = String::new();
        writeln!(
            &mut formatted,
            "Validation failed for the following inputs:"
        )
        .unwrap(); // infallible: writeln! to an in-memory String never fails
        for path in invalid {
            writeln!(&mut formatted, "  {path}").unwrap(); // infallible: writeln! to an in-memory String never fails
        }
        return Err(anyhow!(formatted));
    }

    Ok(())
}
