#![cfg_attr(target_arch = "wasm32", no_main)]
#![cfg(not(target_arch = "wasm32"))]

use std::process::ExitCode;

use anyhow::Context;
use pico_args::Arguments;

mod changelog;
mod cts;
mod install_agility_sdk;
mod install_warp;
mod miri;
mod run_wasm;
mod sync_repo_files;
mod test;
mod test_wasm;
mod util;
mod vendor_web_sys;

const HELP: &str = "\
Usage: xtask <COMMAND>

Commands:
  cts [<options>] [<test selector...> | -f <test list file...> | -- <args...>]
    Check out, build, and run CTS tests

    If no command-line arguments are specified, runs as if `cts
    -f cts_runner/test.lst --print-output-when=test-fails` were
    specified.

    --skip-checkout             Don't check out the pinned CTS version, use whatever
                                is already checked out.
    --release                   Build and run in release mode
    --llvm-cov                  Run with LLVM code coverage
    --backend <backend>         Specify the backend (metal, dx12, or vulkan). Used
                                to evaluate `fails-if` conditions in the test list.
    --filter <regex>            Filter tests by selector using a regex pattern.
                                Prefix with '!' to invert (exclude matching tests).
                                Applied after all tests are collected.
    --print-output-when         One of `test-fails` or `always`. When no `test
                                selector`, `test list file`, or `args` are
                                specified, this defaults to `test-fails`. Otherwise,
                                this defaults to `always`.
    --enable-external-texture   Enable the external-texture feature. By default it is
                                enabled if `--backend` specifies Metal or DX12,
                                otherwise disabled. External textures do not really
                                work in Deno, but some CTS tests for shaders and
                                pipeline layouts are able to pass.
    --disable-external-texture  Disable the external-texture feature.
    --bin <path>                Run this `cts_runner` binary and do not build one.
    --shard <index>/<count>     Run one part of the selected tests. `index` starts
                                at 1.
    --timings <file>            Times from `--save-timings`. `--shard` uses them to
                                give each shard about the same run time, and to keep
                                each test in the shard that ran it before. A test
                                with no time goes to a shard chosen by hash.
    --save-timings <file>       Write the run time and shard of each test to this file.

  run-wasm
    Build and run web examples

    --release   Build in release mode
    --no-serve  Just build the generated files, don't serve them

  test
    Run tests

    --llvm-cov                    Run tests with LLVM code coverage using the llvm-cov tool
    --list                        List all of the tests and their executables without running them
    --retries                     Number of times to retry failing tests
    --no-require-agility-sdk      Don't fail if the D3D12 Agility SDK cannot be loaded (fall back to system runtime)

    All extra arguments will be forwarded to cargo-nextest (NOT wgpu-info)

  test-wasm
    Run wasm tests in a browser

    --list          List all of the tests and their executables without running them
    --retries       Number of times to retry failing tests
    --show          Show each test's browser window instead of running headless.
    --test-threads  Number of threads nextest will use. This corresponds to the number 
                    of browser pages that can be open at once. If not specified,
                    a default is chosen based on available parallelism.
    --debug         Instead of running tests, just start the test server and keep it
                    running. Tests can then be debugged individually in a browser by visiting
                    the test URL with the test's package name for the `wasm` param
                    and the test's name for the `name` param, for example:
                    http://127.0.0.1:3000/?wasm=wgpu-test&name=wgpu_gpu::buffer_usages::buffer_usage
                    When you run a test this way, check the browser's console for output.

    All extra arguments will be forwarded to cargo-nextest (NOT wgpu-info)

  changelog [from_branch] [to_commit]
    Audit changes in the `CHANGELOG.md` at the root of the repo. Ensure that:

    1. All changes are in an `Unreleased` section.

        `<from_branch>` is used to determine the base of the diff to be performed. The base is set to fork point between `<to_commit>` and this branch.

        `<to_commit>` is the tip of the `git diff` that will be used for checking (1).

    --allow-released-changes  Only reports issues as warnings, rather than reporting errors and forcing a non-zero exit code.

  miri
    Run all miri-compatible tests under miri. Requires a nightly toolchain
    with the x86_64-unknown-linux-gnu target and miri component installed.

    --toolchain <toolchain>   The toolchain to use for miri tests.
                              Must be a nightly toolchain.
                              Defaults to `nightly`.

  sync-repo-files
    Sync agent files and crate licenses from their source-of-truth files

    --check   Check for missing, extra, or different generated files without
              changing them

  vendor-web-sys
    Re-vendor the WebGPU web-sys bindings.

    --no-cleanup        Don't clean up temporary checkout of wasm-bindgen
    One of:
        --path-to-checkout  Path to a local checkout of wasm-bindgen to generate bindings from.
                            This is useful for testing changes to wasm-bindgen
        --version           String that can be passed to `git checkout` to checkout the wasm-bindgen repository.

  install-warp
    Download and install the WARP (D3D12 software implementation) DLL for D3D12 testing.

    --target-dir <dir>    The target directory to install WARP into.
    --profile <profile>   The cargo profile to install WARP for (default: debug)

    Note: Cannot specify both --target-dir and --profile

  install-agility-sdk
    Download and install the D3D12 Agility SDK for testing with a specific D3D12 runtime version.

    Prints the required environment variables (WGPU_DX12_AGILITY_SDK_PATH and
    WGPU_DX12_AGILITY_SDK_VERSION) to stdout after installation.

Options:
  -h, --help  Print help
";

/// Helper macro for printing the help message, then bailing with an error message.
#[macro_export]
macro_rules! bad_arguments {
    ($($arg:tt)*) => {{
        eprintln!("{}", $crate::HELP);
        anyhow::bail!($($arg)*)
    }};
}

fn main() -> anyhow::Result<ExitCode> {
    env_logger::builder()
        .filter_level(log::LevelFilter::Info)
        .parse_default_env()
        .format_indent(Some(0))
        .init();

    let mut args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let passthrough_args = args
        .iter()
        .position(|arg| arg == "--")
        .map(|pos| args.drain(pos..).skip(1).collect());
    let mut args = Arguments::from_vec(args);

    if args.contains(["-h", "--help"]) {
        eprint!("{HELP}");
        return Ok(ExitCode::FAILURE);
    }

    let subcommand = args
        .subcommand()
        .context("Expected subcommand to be UTF-8")?;

    // -- Shell Creation --

    let shell = xshell::Shell::new().context("Couldn't create xshell shell")?;
    shell.change_dir(String::from(env!("CARGO_MANIFEST_DIR")) + "/..");

    match subcommand.as_deref() {
        Some("changelog") => changelog::check_changelog(shell, args)?,
        Some("cts") => cts::run_cts(shell, args, passthrough_args)?,
        Some("run-wasm") => run_wasm::run_wasm(shell, args, passthrough_args)?,
        Some("miri") => miri::run_miri(shell, args)?,
        Some("sync-repo-files") => sync_repo_files::run_sync_repo_files(shell, args)?,
        Some("test") => test::run_tests(shell, args, passthrough_args)?,
        Some("test-wasm") => test_wasm::run_wasm_tests(shell, args, passthrough_args)?,
        Some("vendor-web-sys") => vendor_web_sys::run_vendor_web_sys(shell, args)?,
        Some("install-agility-sdk") => install_agility_sdk::run_install_agility_sdk(shell, args)?,
        Some("install-warp") => install_warp::run_install_warp(shell, args)?,
        Some(subcommand) => {
            bad_arguments!("Unknown subcommand: {}", subcommand)
        }
        None => {
            bad_arguments!("Expected subcommand")
        }
    }

    Ok(ExitCode::SUCCESS)
}
