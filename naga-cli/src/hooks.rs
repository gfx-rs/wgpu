//! Tool hooks run on backend output: spirv-val, spirv-opt, dxc, and the Metal compiler,
//! plus SPIR-V assembly and disassembly for `.spvasm` input and output.
//!
//! Each tool runs as an external executable, found on PATH or given by an explicit path.
//! When naga-cli is built with `static-spirv-tools` or `static-dxc`, the statically linked
//! library is used instead unless an explicit path is given.

use anyhow::{anyhow, bail, Context as _};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Default)]
pub struct Hooks {
    pub spirv_val: bool,
    pub spirv_opt: bool,
    pub dxc: bool,
    pub metallib: bool,
    pub spirv_val_path: Option<PathBuf>,
    pub spirv_opt_path: Option<PathBuf>,
    pub dxc_path: Option<PathBuf>,
    pub xcrun_path: Option<PathBuf>,
}

impl Hooks {
    pub fn any(&self) -> bool {
        self.spirv_val || self.spirv_opt || self.dxc || self.metallib
    }

    /// Run spirv-opt (if requested) and then spirv-val (if requested) on `spirv`, returning
    /// the possibly optimized module.
    pub fn process_spirv(&self, mut spirv: Vec<u8>) -> anyhow::Result<Vec<u8>> {
        let target_env = spirv_target_env(&spirv)?;
        if self.spirv_opt {
            spirv = match self.spirv_opt_path {
                Some(ref tool) => external_spirv_opt(tool, &spirv, target_env)?,
                None => default_spirv_opt(&spirv, target_env)?,
            };
        }
        if self.spirv_val {
            match self.spirv_val_path {
                Some(ref tool) => external_spirv_val(tool, &spirv, target_env)?,
                None => default_spirv_val(&spirv, target_env)?,
            }
        }
        Ok(spirv)
    }

    /// Compile entry point `name` of `hlsl` to DXIL.
    pub fn compile_dxil(
        &self,
        hlsl: &str,
        name: &str,
        stage: naga::ShaderStage,
        model: naga::back::hlsl::ShaderModel,
    ) -> anyhow::Result<Vec<u8>> {
        let profile = dxc_profile(stage, model);
        let args = ["-T", profile.as_str(), "-E", name];
        let result = match self.dxc_path {
            Some(ref tool) => external_dxc(tool, hlsl, &args),
            None => {
                check_default_dxc_shader_model(model)?;
                default_dxc(hlsl, &args)
            }
        };
        result.with_context(|| format!("dxc failed for entry `{name}` ({profile})"))
    }

    /// Compile `msl` to a `.metallib` with the Metal toolchain (`xcrun metal` and
    /// `xcrun metallib`).
    pub fn compile_metallib(&self, msl: &str, lang_version: (u8, u8)) -> anyhow::Result<Vec<u8>> {
        let xcrun = find_tool("xcrun", "xcrun", &self.xcrun_path)?;
        let dir = tempfile::tempdir()?;
        let metal_path = dir.path().join("shader.metal");
        let air_path = dir.path().join("shader.air");
        let lib_path = dir.path().join("shader.metallib");
        fs::write(&metal_path, msl)?;
        run(
            Command::new(&xcrun)
                .args(["-sdk", "macosx", "metal"])
                .arg(metal_std_flag(lang_version))
                .arg("-c")
                .arg(&metal_path)
                .arg("-o")
                .arg(&air_path),
            "metal",
        )?;
        run(
            Command::new(&xcrun)
                .args(["-sdk", "macosx", "metallib"])
                .arg(&air_path)
                .arg("-o")
                .arg(&lib_path),
            "metallib",
        )?;
        Ok(fs::read(&lib_path)?)
    }
}

/// Assemble SPIR-V assembly text. The target version comes from a `; Version: X.Y` header
/// comment, as written by naga's disassembly, and defaults to SPIR-V 1.6.
pub fn assemble_spirv(text: &[u8], spirv_as_path: &Option<PathBuf>) -> anyhow::Result<Vec<u8>> {
    let text = std::str::from_utf8(text).context("SPIR-V assembly is not valid UTF-8")?;
    let version = spirv_asm_version(text)?.unwrap_or((1, 6));
    match *spirv_as_path {
        Some(ref tool) => external_spirv_as(tool, text, version),
        None => default_spirv_as(text, version),
    }
}

/// Disassemble a SPIR-V module to the text format of naga's `.spvasm` snapshots.
pub fn disassemble_spirv(words: Vec<u32>) -> anyhow::Result<String> {
    use rspirv::binary::Disassemble as _;
    let module =
        rspirv::dr::load_words(words).map_err(|e| anyhow!("failed to disassemble SPIR-V: {e}"))?;
    Ok(module.disassemble())
}

fn spirv_asm_version(text: &str) -> anyhow::Result<Option<(u8, u8)>> {
    let Some(version) = text
        .lines()
        .take_while(|line| line.trim_start().starts_with(';'))
        .find_map(|line| line.trim_start().strip_prefix("; Version:"))
    else {
        return Ok(None);
    };
    let version = version.trim();
    version
        .split_once('.')
        .and_then(|(major, minor)| Some((major.parse().ok()?, minor.parse().ok()?)))
        .map(Some)
        .ok_or_else(|| anyhow!("invalid `; Version:` header in SPIR-V assembly: `{version}`"))
}

/// Map a shader stage + HLSL shader model to a DXC target profile, e.g. `cs_6_0`.
pub fn dxc_profile(stage: naga::ShaderStage, model: naga::back::hlsl::ShaderModel) -> String {
    let prefix = match stage {
        naga::ShaderStage::Vertex => "vs",
        naga::ShaderStage::Fragment => "ps",
        naga::ShaderStage::Compute => "cs",
        naga::ShaderStage::Mesh => "ms",
        naga::ShaderStage::Task => "as",
        // Ray-tracing stages compile under lib_*; fall back to lib for anything else.
        _ => "lib",
    };
    format!("{prefix}_{}", model.to_str())
}

/// The `-std=` flag for an MSL language version. Versions before 3.0 are platform-specific.
fn metal_std_flag((major, minor): (u8, u8)) -> String {
    if major >= 3 {
        format!("-std=metal{major}.{minor}")
    } else {
        format!("-std=macos-metal{major}.{minor}")
    }
}

/// The universal target environment matching the SPIR-V version in the module header.
fn spirv_target_env(spirv: &[u8]) -> anyhow::Result<(u8, u8)> {
    let word = spirv
        .get(4..8)
        .ok_or_else(|| anyhow!("SPIR-V output is too short to contain a header"))?;
    let version = u32::from_le_bytes(word.try_into().unwrap());
    Ok(((version >> 16) as u8, (version >> 8) as u8))
}

/// Use the explicit tool path if given, else locate the tool on PATH.
fn find_tool(name: &str, flag: &str, explicit: &Option<PathBuf>) -> anyhow::Result<PathBuf> {
    if let Some(path) = explicit {
        return Ok(path.clone());
    }
    which::which(name).map_err(|_| {
        anyhow!(
            "`{name}` was not found on PATH; install it, pass --{flag}-path, or remove the \
             corresponding flag"
        )
    })
}

fn run(command: &mut Command, name: &str) -> anyhow::Result<()> {
    let output = command
        .stdin(std::process::Stdio::null())
        .output()
        .with_context(|| {
            format!(
                "failed to run {name} ({})",
                Path::new(command.get_program()).display()
            )
        })?;
    if !output.status.success() {
        bail!(
            "{name} failed:\n{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(())
}

fn external_spirv_val(tool: &Path, spirv: &[u8], (major, minor): (u8, u8)) -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("shader.spv");
    fs::write(&path, spirv)?;
    run(
        Command::new(tool)
            .arg("--target-env")
            .arg(format!("spv{major}.{minor}"))
            .arg(&path),
        "spirv-val",
    )
}

fn external_spirv_as(tool: &Path, text: &str, (major, minor): (u8, u8)) -> anyhow::Result<Vec<u8>> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("shader.spvasm");
    let output = dir.path().join("shader.spv");
    fs::write(&input, text)?;
    run(
        Command::new(tool)
            .arg("--target-env")
            .arg(format!("spv{major}.{minor}"))
            .arg(&input)
            .arg("-o")
            .arg(&output),
        "spirv-as",
    )?;
    Ok(fs::read(&output)?)
}

fn external_spirv_opt(
    tool: &Path,
    spirv: &[u8],
    (major, minor): (u8, u8),
) -> anyhow::Result<Vec<u8>> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("in.spv");
    let output = dir.path().join("out.spv");
    fs::write(&input, spirv)?;
    run(
        Command::new(tool)
            .arg(format!("--target-env=spv{major}.{minor}"))
            .arg("-O")
            .arg(&input)
            .arg("-o")
            .arg(&output),
        "spirv-opt",
    )?;
    Ok(fs::read(&output)?)
}

fn external_dxc(tool: &Path, hlsl: &str, args: &[&str]) -> anyhow::Result<Vec<u8>> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("shader.hlsl");
    let output = dir.path().join("shader.dxil");
    fs::write(&input, hlsl)?;
    run(
        Command::new(tool)
            .arg(&input)
            .args(args)
            .arg("-Fo")
            .arg(&output),
        "dxc",
    )?;
    Ok(fs::read(&output)?)
}

#[cfg(not(feature = "static-spirv-tools"))]
fn default_spirv_val(spirv: &[u8], target_env: (u8, u8)) -> anyhow::Result<()> {
    external_spirv_val(
        &find_tool("spirv-val", "spirv-val", &None)?,
        spirv,
        target_env,
    )
}

#[cfg(not(feature = "static-spirv-tools"))]
fn default_spirv_as(text: &str, version: (u8, u8)) -> anyhow::Result<Vec<u8>> {
    external_spirv_as(&find_tool("spirv-as", "spirv-as", &None)?, text, version)
}

#[cfg(not(feature = "static-spirv-tools"))]
fn default_spirv_opt(spirv: &[u8], target_env: (u8, u8)) -> anyhow::Result<Vec<u8>> {
    external_spirv_opt(
        &find_tool("spirv-opt", "spirv-opt", &None)?,
        spirv,
        target_env,
    )
}

#[cfg(not(feature = "static-dxc"))]
const fn check_default_dxc_shader_model(
    _model: naga::back::hlsl::ShaderModel,
) -> anyhow::Result<()> {
    Ok(())
}

#[cfg(not(feature = "static-dxc"))]
fn default_dxc(hlsl: &str, args: &[&str]) -> anyhow::Result<Vec<u8>> {
    external_dxc(&find_tool("dxc", "dxc", &None)?, hlsl, args)
}

#[cfg(feature = "static-spirv-tools")]
use static_spirv_tools::{default_spirv_as, default_spirv_opt, default_spirv_val};

#[cfg(feature = "static-spirv-tools")]
mod static_spirv_tools {
    //! Bindings to the C API of an installed SPIRV-Tools (`libspirv.h`), linked by
    //! `build.rs`.

    use anyhow::bail;
    use core::ffi::{c_char, c_int, c_void, CStr};
    use std::cell::RefCell;

    #[repr(C)]
    struct Position {
        line: usize,
        column: usize,
        index: usize,
    }

    #[repr(C)]
    struct Diagnostic {
        position: Position,
        error: *mut c_char,
        is_text_source: bool,
    }

    #[repr(C)]
    struct ConstBinary {
        code: *const u32,
        word_count: usize,
    }

    #[repr(C)]
    struct Binary {
        code: *mut u32,
        word_count: usize,
    }

    type MessageConsumer = extern "C" fn(c_int, *const c_char, *const Position, *const c_char);

    const SPV_SUCCESS: c_int = 0;

    unsafe extern "C" {
        fn spvContextCreate(env: c_int) -> *mut c_void;
        fn spvContextDestroy(context: *mut c_void);
        fn spvValidatorOptionsCreate() -> *mut c_void;
        fn spvValidatorOptionsDestroy(options: *mut c_void);
        fn spvValidateWithOptions(
            context: *const c_void,
            options: *const c_void,
            binary: *const ConstBinary,
            diagnostic: *mut *mut Diagnostic,
        ) -> c_int;
        fn spvDiagnosticDestroy(diagnostic: *mut Diagnostic);
        fn spvTextToBinary(
            context: *const c_void,
            text: *const c_char,
            length: usize,
            binary: *mut *mut Binary,
            diagnostic: *mut *mut Diagnostic,
        ) -> c_int;
        fn spvOptimizerCreate(env: c_int) -> *mut c_void;
        fn spvOptimizerDestroy(optimizer: *mut c_void);
        fn spvOptimizerSetMessageConsumer(optimizer: *mut c_void, consumer: MessageConsumer);
        fn spvOptimizerRegisterPerformancePasses(optimizer: *mut c_void);
        fn spvOptimizerOptionsCreate() -> *mut c_void;
        fn spvOptimizerOptionsDestroy(options: *mut c_void);
        fn spvOptimizerRun(
            optimizer: *mut c_void,
            binary: *const u32,
            word_count: usize,
            optimized: *mut *mut Binary,
            options: *const c_void,
        ) -> c_int;
        fn spvBinaryDestroy(binary: *mut Binary);
    }

    /// `spv_target_env` values for SPIR-V 1.0 through 1.6.
    fn target_env(version: (u8, u8)) -> anyhow::Result<c_int> {
        Ok(match version {
            (1, 0) => 0,
            (1, 1) => 2,
            (1, 2) => 10,
            (1, 3) => 17,
            (1, 4) => 20,
            (1, 5) => 22,
            (1, 6) => 24,
            (major, minor) => bail!("SPIR-V {major}.{minor} is not supported by SPIRV-Tools"),
        })
    }

    fn words(spirv: &[u8]) -> anyhow::Result<Vec<u32>> {
        if !spirv.len().is_multiple_of(4) {
            bail!("SPIR-V output is not a whole number of words");
        }
        Ok(spirv
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect())
    }

    pub fn default_spirv_val(spirv: &[u8], version: (u8, u8)) -> anyhow::Result<()> {
        let words = words(spirv)?;
        let env = target_env(version)?;
        let binary = ConstBinary {
            code: words.as_ptr(),
            word_count: words.len(),
        };
        // SAFETY: `binary` points to `words`, which outlives the call. The context, options
        // and diagnostic are each destroyed exactly once.
        unsafe {
            let context = spvContextCreate(env);
            let options = spvValidatorOptionsCreate();
            let mut diagnostic = core::ptr::null_mut();
            let result = spvValidateWithOptions(context, options, &binary, &mut diagnostic);
            let message = if diagnostic.is_null() || (*diagnostic).error.is_null() {
                String::new()
            } else {
                CStr::from_ptr((*diagnostic).error)
                    .to_string_lossy()
                    .into_owned()
            };
            spvDiagnosticDestroy(diagnostic);
            spvValidatorOptionsDestroy(options);
            spvContextDestroy(context);
            if result != SPV_SUCCESS {
                bail!("spirv-val failed:\n{message}");
            }
        }
        Ok(())
    }

    pub fn default_spirv_as(text: &str, version: (u8, u8)) -> anyhow::Result<Vec<u8>> {
        let env = target_env(version)?;
        // SAFETY: `text` outlives the call and its length is passed explicitly. The assembled
        // binary is copied out before it is destroyed, and every object is destroyed once.
        unsafe {
            let context = spvContextCreate(env);
            let mut binary = core::ptr::null_mut();
            let mut diagnostic = core::ptr::null_mut();
            let result = spvTextToBinary(
                context,
                text.as_ptr().cast(),
                text.len(),
                &mut binary,
                &mut diagnostic,
            );
            let assembled = if result == SPV_SUCCESS && !binary.is_null() {
                let words = core::slice::from_raw_parts((*binary).code, (*binary).word_count);
                Ok(words.iter().flat_map(|w| w.to_le_bytes()).collect())
            } else if diagnostic.is_null() || (*diagnostic).error.is_null() {
                Err(anyhow::anyhow!("spirv-as failed"))
            } else {
                let position = &(*diagnostic).position;
                Err(anyhow::anyhow!(
                    "spirv-as failed:\n{}:{}: {}",
                    position.line + 1,
                    position.column + 1,
                    CStr::from_ptr((*diagnostic).error).to_string_lossy()
                ))
            };
            if !binary.is_null() {
                spvBinaryDestroy(binary);
            }
            spvDiagnosticDestroy(diagnostic);
            spvContextDestroy(context);
            assembled
        }
    }

    thread_local! {
        static OPT_MESSAGES: RefCell<String> = const { RefCell::new(String::new()) };
    }

    extern "C" fn collect_message(
        _level: c_int,
        _source: *const c_char,
        _position: *const Position,
        message: *const c_char,
    ) {
        if message.is_null() {
            return;
        }
        // SAFETY: SPIRV-Tools passes a null-terminated string valid for this call.
        let message = unsafe { CStr::from_ptr(message) }.to_string_lossy();
        OPT_MESSAGES.with_borrow_mut(|messages| {
            messages.push_str(&message);
            messages.push('\n');
        });
    }

    pub fn default_spirv_opt(spirv: &[u8], version: (u8, u8)) -> anyhow::Result<Vec<u8>> {
        let words = words(spirv)?;
        let env = target_env(version)?;
        OPT_MESSAGES.with_borrow_mut(String::clear);
        // SAFETY: the input points to `words`, which outlives the call. The optimized binary
        // is copied out before it is destroyed, and every object is destroyed exactly once.
        let optimized = unsafe {
            let optimizer = spvOptimizerCreate(env);
            spvOptimizerSetMessageConsumer(optimizer, collect_message);
            spvOptimizerRegisterPerformancePasses(optimizer);
            let options = spvOptimizerOptionsCreate();
            let mut binary = core::ptr::null_mut();
            let result =
                spvOptimizerRun(optimizer, words.as_ptr(), words.len(), &mut binary, options);
            let optimized = if result == SPV_SUCCESS && !binary.is_null() {
                let words = core::slice::from_raw_parts((*binary).code, (*binary).word_count);
                Some(
                    words
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
            } else {
                None
            };
            if !binary.is_null() {
                spvBinaryDestroy(binary);
            }
            spvOptimizerOptionsDestroy(options);
            spvOptimizerDestroy(optimizer);
            optimized
        };
        optimized.ok_or_else(|| {
            anyhow::anyhow!(
                "spirv-opt failed:\n{}",
                OPT_MESSAGES.with_borrow(Clone::clone)
            )
        })
    }
}

#[cfg(feature = "static-dxc")]
use static_dxc::{check_default_dxc_shader_model, default_dxc};

#[cfg(feature = "static-dxc")]
mod static_dxc {
    //! Bindings to the C API of the DXC build from mach-dxcompiler.

    use anyhow::bail;
    use core::ffi::{c_char, c_void};
    use std::ffi::CString;

    // Links the static library.
    use mach_dxcompiler_rs as _;

    #[repr(C)]
    struct CompileOptions {
        code: *const c_char,
        code_len: usize,
        args: *const *const c_char,
        args_len: usize,
        include_callbacks: *mut c_void,
    }

    unsafe extern "C" {
        fn MachDxcompilerInvokeDllMain();
        fn machDxcInit() -> *mut c_void;
        fn machDxcCompile(compiler: *mut c_void, options: *mut CompileOptions) -> *mut c_void;
        fn machDxcCompileResultGetError(result: *mut c_void) -> *mut c_void;
        fn machDxcCompileResultGetObject(result: *mut c_void) -> *mut c_void;
        fn machDxcCompileResultDeinit(result: *mut c_void);
        fn machDxcCompileObjectGetBytes(object: *mut c_void) -> *const c_char;
        fn machDxcCompileObjectGetBytesLength(object: *mut c_void) -> usize;
        fn machDxcCompileObjectDeinit(object: *mut c_void);
        fn machDxcCompileErrorGetString(error: *mut c_void) -> *const c_char;
        fn machDxcCompileErrorGetStringLength(error: *mut c_void) -> usize;
        fn machDxcCompileErrorDeinit(error: *mut c_void);
    }

    /// The statically linked DXC (mach-dxcompiler, November 2024) only accepts these.
    pub fn check_default_dxc_shader_model(
        model: naga::back::hlsl::ShaderModel,
    ) -> anyhow::Result<()> {
        use naga::back::hlsl::ShaderModel as M;
        match model {
            M::V6_0 | M::V6_1 | M::V6_2 | M::V6_3 | M::V6_4 | M::V6_5 | M::V6_6 | M::V6_7 => Ok(()),
            _ => bail!(
                "the statically linked DXC supports shader models 6.0 to 6.7, not {}; pass \
                 --hlsl-shader-model 60..67, or --dxc-path to use an external dxc",
                model.to_str()
            ),
        }
    }

    /// The process-wide compiler. Creating and destroying more than one crashes, so it is
    /// created once and never destroyed.
    struct Compiler(*mut c_void);

    // SAFETY: the compiler is only used while holding `COMPILER`'s lock.
    unsafe impl Send for Compiler {}

    static COMPILER: std::sync::Mutex<Option<Compiler>> = std::sync::Mutex::new(None);

    pub fn default_dxc(hlsl: &str, args: &[&str]) -> anyhow::Result<Vec<u8>> {
        let mut guard = COMPILER.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            // SAFETY: initializes the library once, as `mach_dxcompiler_rs::DxcCreateInstance`
            // does, before creating the only compiler.
            let compiler = unsafe {
                MachDxcompilerInvokeDllMain();
                machDxcInit()
            };
            if compiler.is_null() {
                bail!("failed to initialize the statically linked DXC");
            }
            *guard = Some(Compiler(compiler));
        }
        let compiler = guard.as_ref().unwrap().0;

        let args = args
            .iter()
            .map(|a| CString::new(*a))
            .collect::<Result<Vec<_>, _>>()?;
        let arg_ptrs: Vec<*const c_char> = args.iter().map(|a| a.as_ptr()).collect();
        let mut options = CompileOptions {
            code: hlsl.as_ptr().cast(),
            code_len: hlsl.len(),
            args: arg_ptrs.as_ptr(),
            args_len: arg_ptrs.len(),
            include_callbacks: core::ptr::null_mut(),
        };

        // SAFETY: `options` points to `hlsl` and `args`, which outlive the call, and the
        // compiler is used under the lock. Every object returned by the library is released
        // exactly once below, and the byte slices are copied out before their owners are
        // released.
        unsafe {
            let result = machDxcCompile(compiler, &mut options);
            let object = machDxcCompileResultGetObject(result);
            let error = machDxcCompileResultGetError(result);
            let message = if error.is_null() {
                String::new()
            } else {
                let ptr = machDxcCompileErrorGetString(error).cast::<u8>();
                let len = machDxcCompileErrorGetStringLength(error);
                let message =
                    String::from_utf8_lossy(core::slice::from_raw_parts(ptr, len)).into_owned();
                machDxcCompileErrorDeinit(error);
                message
            };
            let bytes = if object.is_null() {
                None
            } else {
                let ptr = machDxcCompileObjectGetBytes(object).cast::<u8>();
                let len = machDxcCompileObjectGetBytesLength(object);
                let bytes = core::slice::from_raw_parts(ptr, len).to_vec();
                machDxcCompileObjectDeinit(object);
                Some(bytes)
            };
            machDxcCompileResultDeinit(result);
            match bytes {
                Some(bytes) if !bytes.is_empty() => Ok(bytes),
                _ => bail!("{message}"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{dxc_profile, metal_std_flag, spirv_asm_version, spirv_target_env};
    use naga::back::hlsl::ShaderModel;
    use naga::ShaderStage;

    #[test]
    fn profile_mapping() {
        assert_eq!(
            dxc_profile(ShaderStage::Vertex, ShaderModel::V6_0),
            "vs_6_0"
        );
        assert_eq!(
            dxc_profile(ShaderStage::Fragment, ShaderModel::V6_2),
            "ps_6_2"
        );
        assert_eq!(
            dxc_profile(ShaderStage::Compute, ShaderModel::V6_0),
            "cs_6_0"
        );
        assert_eq!(dxc_profile(ShaderStage::Mesh, ShaderModel::V6_5), "ms_6_5");
        assert_eq!(dxc_profile(ShaderStage::Task, ShaderModel::V6_5), "as_6_5");
    }

    #[test]
    fn metal_std_flags() {
        assert_eq!(metal_std_flag((2, 4)), "-std=macos-metal2.4");
        assert_eq!(metal_std_flag((3, 1)), "-std=metal3.1");
    }

    #[test]
    fn spirv_version_from_header() {
        let header = [0x07230203u32, 0x0001_0300, 0, 0, 0];
        let bytes: Vec<u8> = header.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(spirv_target_env(&bytes).unwrap(), (1, 3));
        assert!(spirv_target_env(&bytes[..4]).is_err());
    }

    #[test]
    fn spirv_asm_version_from_header_comment() {
        let text = "; SPIR-V\n; Version: 1.5\n; Generator: rspirv\nOpCapability Shader\n";
        assert_eq!(spirv_asm_version(text).unwrap(), Some((1, 5)));
        assert_eq!(spirv_asm_version("OpCapability Shader\n").unwrap(), None);
        assert_eq!(
            spirv_asm_version("OpCapability Shader\n; Version: 1.2\n").unwrap(),
            None
        );
        assert!(spirv_asm_version("; Version: one\n").is_err());
    }
}
