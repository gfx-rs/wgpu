//! Interface for running the WebGPU CTS (Conformance Test Suite) against wgpu.
//!
//! To run the default set of tests from `cts_runner/test.lst`:
//!
//! ```sh
//! cargo xtask cts
//! ```
//!
//! To run a specific test selector:
//!
//! ```sh
//! cargo xtask cts 'webgpu:api,operation,command_buffer,basic:*'
//! ```
//!
//! You can also supply your own test list in a file:
//!
//! ```sh
//! cargo xtask cts -f your_tests.lst
//! ```
//!
//! Each line in a test list file is a test selector that will be passed to the
//! CTS's own command line runner. Note that wildcards may only be used to specify
//! running all tests in a file, or all subtests in a test.
//!
//! A test line may optionally contain a `fails-if(backend)` clause. This
//! indicates that the test should be skipped on that backend, however, the
//! runner will only do so if the `--backend` flag is passed to tell it where
//! it is running.
//!
//! Lines starting with `//` or `#` in the test list are treated as comments and
//! ignored.

use anyhow::{anyhow, bail, Context};
use core::fmt;
use pico_args::Arguments;
use regex_lite::{Regex, RegexBuilder};
use std::{
    collections::BTreeMap,
    env,
    ffi::OsString,
    fmt::Write as _,
    hash::{DefaultHasher, Hash, Hasher},
    sync::LazyLock,
    time::Instant,
};
use xshell::Shell;

use crate::util::{git_version_at_least, parse_binary_from_cargo_json};

/// Path within the repository where the CTS will be checked out.
const CTS_CHECKOUT_PATH: &str = "cts";

/// Path within the repository to a file containing the git revision of the CTS to check out.
const CTS_REVISION_PATH: &str = "cts_runner/revision.txt";

/// URL of the CTS git repository.
const CTS_GIT_URL: &str = "https://github.com/gpuweb/cts.git";

/// Path to default CTS test list.
const CTS_DEFAULT_TEST_LIST: &str = "cts_runner/test.lst";

#[derive(Default)]
struct TestLine {
    pub selector: OsString,
    pub fails_if: Vec<String>,
}

#[derive(Clone, Copy, Debug)]
enum PrintOutputWhen {
    TestFails,
    Always,
}

pub fn run_cts(
    shell: Shell,
    mut args: Arguments,
    passthrough_args: Option<Vec<OsString>>,
) -> anyhow::Result<()> {
    let skip_checkout = args.contains("--skip-checkout");
    let llvm_cov = args.contains("--llvm-cov");
    let release = args.contains("--release");
    let prebuilt_bin = args.opt_value_from_str::<_, String>("--bin")?;
    let shard = args
        .opt_value_from_fn("--shard", parse_shard)
        .context("Invalid `--shard` value; expected `<index>/<count>`")?;
    let timings_path = args.opt_value_from_str::<_, String>("--timings")?;
    let save_timings_path = args.opt_value_from_str::<_, String>("--save-timings")?;

    // This is used in the Vulkan hal to waive pre-existing validation
    // errors in the CTS, until they can be fixed.
    shell.set_var("WGPU_CTS_XTASK", "1");

    let output_filter = args
        .opt_value_from_str::<_, String>("--print-output-when")?
        .map(|f| {
            let values = [
                ("test-fails", PrintOutputWhen::TestFails),
                ("always", PrintOutputWhen::Always),
            ];
            let lowered = f.to_ascii_lowercase();
            values
                .iter()
                .find_map(|(cli_str, enum_value)| (&*lowered == *cli_str).then_some(*enum_value))
                .ok_or_else(|| {
                    anyhow!(
                        "`{f}` is not a valid `--print-output-when` value; expected one of {}",
                        fmt::from_fn(|f| {
                            f.debug_list()
                                .entries(values.iter().map(|(cli, _enum)| cli))
                                .finish()
                        })
                    )
                })
        })
        .transpose()?;

    let running_on_backend = args.opt_value_from_str::<_, String>("--backend")?;
    let enable_external_texture = args.contains("--enable-external-texture")
        || (!args.contains("--disable-external-texture")
            && running_on_backend
                .as_ref()
                .is_some_and(|b| ["metal", "dx12"].contains(&b.as_str())));

    let mut filter_pattern = args.opt_value_from_str::<_, String>("--filter")?;
    let mut filter_invert = false;

    if let Some(filter) = filter_pattern.as_deref() {
        if let Some(filter) = filter.strip_prefix('!') {
            filter_pattern = Some(filter.to_owned());
            filter_invert = true;
        }
    }

    // Compile filter regex early to fail fast on invalid patterns
    let filter = if let Some(pattern) = filter_pattern {
        Some(
            Regex::new(&pattern)
                .context(format!("Invalid regex pattern '{pattern}' for --filter"))?,
        )
    } else {
        None
    };

    let mut list_files = Vec::<OsString>::new();
    while let Some(file) = args.opt_value_from_str("-f")? {
        list_files.push(file);
    }

    let mut tests = args
        .finish()
        .into_iter()
        .map(|selector| TestLine {
            selector,
            ..Default::default()
        })
        .collect::<Vec<_>>();

    if let Some(backend) = &running_on_backend {
        shell.set_var("DENO_WEBGPU_BACKEND", backend);
    } else if !list_files.is_empty() || tests.is_empty() {
        log::warn!("The `--backend` option was not provided. `fails-if` conditions and external");
        log::warn!("texture support are handled correctly only when a backend is specified.");
    }

    #[cfg(windows)]
    if running_on_backend.as_ref().is_none_or(|b| b == "dx12") {
        const DENO_WEBGPU_DX12_COMPILER: &str = "DENO_WEBGPU_DX12_COMPILER";
        const DEFAULT_DX12_COMPILER: &str = "dynamicdxc";

        match shell.var(DENO_WEBGPU_DX12_COMPILER) {
            Ok(value) => {
                log::info!("Using `{DENO_WEBGPU_DX12_COMPILER}` = {value:?} from environment")
            }
            Err(_) => {
                shell.set_var(DENO_WEBGPU_DX12_COMPILER, DEFAULT_DX12_COMPILER);
                log::info!(
                    "Using default `{DENO_WEBGPU_DX12_COMPILER}` = {DEFAULT_DX12_COMPILER:?}"
                );
            }
        }
    }

    let mut default_output_filter = PrintOutputWhen::Always;

    if tests.is_empty() && list_files.is_empty() {
        if passthrough_args.is_none() {
            log::info!("Reading default test list from {CTS_DEFAULT_TEST_LIST}");
            list_files.push(OsString::from(CTS_DEFAULT_TEST_LIST));

            default_output_filter = PrintOutputWhen::TestFails;
        }
    } else if passthrough_args.is_some() {
        bail!("Test(s) and test list(s) are incompatible with passthrough arguments.");
    }

    let output_filter = output_filter.unwrap_or(default_output_filter);

    for file in list_files {
        tests.extend(shell.read_file(file)?.lines().filter_map(|line| {
            static TEST_LINE_REGEX: LazyLock<Regex> = LazyLock::new(|| {
                RegexBuilder::new(
                    r#"(?:fails-if\s*\(\s*(?<fails_if>\w+(?:,\w+)*?)\s*\)\s+)?(?<selector>.*)"#,
                )
                .build()
                .unwrap()
            });

            let trimmed = line.trim();
            let is_comment = trimmed.starts_with("//") || trimmed.starts_with("#");
            let captures = TEST_LINE_REGEX
                .captures(trimmed)
                .expect("Invalid test line: {trimmed}");
            (!trimmed.is_empty() && !is_comment).then(|| TestLine {
                selector: OsString::from(&captures["selector"]),
                fails_if: captures
                    .name("fails_if")
                    .map(|m| {
                        m.as_str()
                            .split_terminator(',')
                            .map(|m| m.to_string())
                            .collect()
                    })
                    .unwrap_or_default(),
            })
        }))
    }

    // Apply filter if specified
    if let Some(ref filter) = filter {
        let original_count = tests.len();
        tests.retain(|test| {
            let selector_str = test.selector.to_string_lossy();
            let matched = filter.is_match(&selector_str);
            if filter_invert {
                !matched
            } else {
                matched
            }
        });
        let filtered_count = tests.len();
        if filtered_count == original_count {
            log::warn!("Filter did not exclude any tests");
        } else if filtered_count != 0 {
            log::info!(
                "Filter selected {filtered_count} of {original_count} test{}",
                if original_count == 1 { "" } else { "s" },
            );
        } else if filtered_count == 0 {
            bail!("Filter did not select any tests");
        } else {
            bail!("Filtering introduced additional tests??");
        }
    }

    let timings = match &timings_path {
        Some(path) => parse_timings(&shell.read_file(path)?),
        None => BTreeMap::new(),
    };
    if let Some((index, count)) = shard {
        let selectors = tests
            .iter()
            .map(|test| test.selector.to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        let mut shards = assign_shards(&selectors, &timings, count).into_iter();
        tests.retain(|_| shards.next() == Some(index - 1));
        log::info!(
            "Shard {index}/{count} runs {} of {} tests",
            tests.len(),
            selectors.len()
        );
    }
    let save_timings_path = save_timings_path.map(std::path::absolute).transpose()?;
    let prebuilt_bin = prebuilt_bin.map(std::path::absolute).transpose()?;

    let wgpu_cargo_toml = std::path::absolute(shell.current_dir().join("Cargo.toml"))
        .context("Failed to get path to `Cargo.toml`")?;

    let cts_revision = shell
        .read_file(CTS_REVISION_PATH)
        .context(format!(
            "Failed to read CTS git SHA from `{CTS_REVISION_PATH}`"
        ))?
        .trim()
        .to_string();

    if !shell.path_exists(CTS_CHECKOUT_PATH) {
        if skip_checkout {
            bail!("Skipping CTS checkout doesn't make sense when CTS is not present");
        }
        let mut cmd = shell
            .cmd("git")
            .args(["clone", CTS_GIT_URL, CTS_CHECKOUT_PATH])
            .quiet();

        if git_version_at_least(&shell, [2, 49, 0])? {
            log::info!("Cloning CTS shallowly with revision {cts_revision}");
            cmd = cmd.args(["--depth=1", "--revision", &cts_revision]);
            cmd = cmd.args([
                "-c",
                "remote.origin.fetch=+refs/heads/gh-pages:refs/remotes/origin/gh-pages",
                "-c",
                "advice.detachedHead=false",
            ]);
        } else {
            log::info!("Cloning full checkout of CTS with revision {cts_revision}");
            cmd = cmd.args(["-b", "gh-pages", "--single-branch"]);
        }

        cmd.run().context("Failed to clone CTS")?;

        shell.change_dir(CTS_CHECKOUT_PATH);
    } else if !skip_checkout {
        shell.change_dir(CTS_CHECKOUT_PATH);

        // For new clones, this is set by the cloning commands above, but older
        // clones may not have it. Eventually this can be removed.
        if shell
            .cmd("git")
            .args(["config", "--get", "remote.origin.fetch"])
            .quiet()
            .ignore_stdout()
            .ignore_stderr()
            .run()
            .is_err()
        {
            shell
                .cmd("git")
                .args([
                    "config",
                    "remote.origin.fetch",
                    "+refs/heads/gh-pages:refs/remotes/origin/gh-pages",
                ])
                .quiet()
                .run()
                .context("Failed setting git config")?;
        }

        // If we don't have the CTS commit we want, try to fetch it.
        if shell
            .cmd("git")
            .args(["cat-file", "commit", &cts_revision])
            .quiet()
            .ignore_stdout()
            .ignore_stderr()
            .run()
            .is_err()
        {
            log::info!("Fetching CTS");
            shell
                .cmd("git")
                .args(["fetch", "--quiet"])
                .quiet()
                .run()
                .context("Failed to fetch CTS")?;
        }
    } else {
        shell.change_dir(CTS_CHECKOUT_PATH);
    }

    if !skip_checkout {
        log::info!("Checking out CTS");
        shell
            .cmd("git")
            .args(["checkout", "--quiet", &cts_revision])
            .quiet()
            .run()
            .context("Failed to check out CTS")?;
    } else {
        log::info!("Skipping CTS checkout because --skip-checkout was specified");
    }

    let mut cargo_opts: Vec<OsString> = vec![
        "--manifest-path".into(),
        wgpu_cargo_toml.into(),
        "-p".into(),
        "cts_runner".into(),
        "--bin".into(),
        "cts_runner".into(),
    ];
    if release {
        cargo_opts.push("--release".into());
    }

    let env_vars = if llvm_cov && env::var("CARGO_LLVM_COV_SHOW_ENV").is_err() {
        // Typically coverage runs are done via cargo with `cargo llvm-cov run`, but we want
        // to run the coverage-instrumented binary directly because that is much faster than
        // invoking `cargo` repeatedly for each CTS test selector. Running it directly requires
        // setting some environment variables output by `cargo llvm-cov show-env`. See
        // <https://github.com/taiki-e/cargo-llvm-cov/blob/main/README.md#get-coverage-of-external-tests>
        //
        // In CI the variables are set by the GitHub workflow, which we detect by checking
        // whether `CARGO_LLVM_COV_SHOW_ENV` is already set. If the environment variables
        // have not been set already, query them now so we can add them to the commands
        // we run.
        let env = shell
            .cmd("cargo")
            .args(["llvm-cov", "--no-cfg-coverage", "show-env"])
            .read()
            .context("Failed to get `llvm-cov` environment variables")?
            .lines()
            .filter_map(|line| {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    None
                } else {
                    line.split_once('=')
                }
            })
            .map(|(key, value)| {
                let value = value.trim_matches('"').trim_matches('\'');
                (key.to_string(), value.to_string())
            })
            .collect::<Vec<_>>()
            .into_iter();

        // Avoid conflicts between coverage and non-coverage build artifacts.
        // This is recommended by the `cargo-llvm-cov` docs.
        shell
            .cmd("cargo")
            .envs(env.clone())
            .args(["llvm-cov", "clean", "--workspace"])
            .run()
            .context("Failed to run `llvm-cov clean`")?;

        env
    } else {
        vec![].into_iter()
    };

    let bin = match prebuilt_bin {
        Some(bin) => bin,
        None => {
            let build_output = shell
                .cmd("cargo")
                .envs(env_vars.clone())
                .args(["build", "--message-format", "json-render-diagnostics"])
                .args(&cargo_opts)
                .read()
                .context("Failed to build `cts_runner`")?;

            parse_binary_from_cargo_json(&build_output)
                .context("Failed to identify executable from cargo build output")?
                .into()
        }
    };

    let cts_bin = &["./tools/run_deno", "--verbose"];

    if let Some(passthrough_args) = passthrough_args {
        return Ok(shell
            .cmd(bin)
            .envs(env_vars)
            .args(cts_bin)
            .args(enable_external_texture.then_some("--enable-external-texture"))
            .args(&passthrough_args)
            .run()?);
    }

    log::info!("Running CTS");
    let mut new_timings = String::new();
    for test in &tests {
        if let Some(running_on_backend) = &running_on_backend {
            if test.fails_if.contains(running_on_backend) {
                log::info!(
                    "Skipping {} on {} backend",
                    test.selector.to_string_lossy(),
                    running_on_backend,
                );
                continue;
            }
        }

        if let PrintOutputWhen::Always = output_filter {
            log::info!("Running {}", test.selector.to_string_lossy());
        }

        let cmd = shell
            .cmd(&bin)
            .envs(env_vars.clone())
            .args(enable_external_texture.then_some("--enable-external-texture"))
            .args(cts_bin)
            .args([&test.selector]);
        let start = Instant::now();

        match output_filter {
            PrintOutputWhen::TestFails => {
                let output = cmd.ignore_status().output().context("Failed to run CTS")?;
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);

                if output.status.success() {
                    if let Some((_, summary)) = stdout.split_once("** Summary **") {
                        println!("\n== Summary for {} ==", test.selector.to_string_lossy());
                        println!("{}", summary.trim());
                    } else {
                        log::info!("Running {}", test.selector.to_string_lossy());
                        print!("{}", stdout);
                        eprint!("{}", stderr);
                    }
                } else {
                    log::info!("Running {}", test.selector.to_string_lossy());
                    print!("{}", stdout);
                    eprint!("{}", stderr);
                    bail!("CTS failed ({})", output.status);
                }
            }
            PrintOutputWhen::Always => {
                cmd.run().context("CTS failed")?;
            }
        }

        writeln!(
            new_timings,
            "{}\t{}\t{}",
            start.elapsed().as_millis(),
            shard.map_or(1, |(index, _)| index),
            test.selector.to_string_lossy()
        )?;
    }

    if let Some(path) = save_timings_path {
        shell.write_file(path, new_timings)?;
    }

    if tests.len() > 1 {
        log::info!("Summary reflects only tests from the last selector, not the entire run.");
    }

    Ok(())
}

/// Parses `<index>/<count>`, where `index` starts at 1.
fn parse_shard(value: &str) -> anyhow::Result<(usize, usize)> {
    let (index, count) = value.split_once('/').context("missing `/`")?;
    let (index, count) = (index.parse()?, count.parse()?);
    if !(1..=count).contains(&index) {
        bail!("shard index {index} is not in 1..={count}");
    }
    Ok((index, count))
}

/// The share of the mean shard time by which a shard can be over the mean.
const SHARD_TOLERANCE_PERCENT: u64 = 10;

/// The run time of a test in milliseconds, and the 1-based shard that ran it.
type Timing = (u64, usize);

/// Parses lines of `<milliseconds>\t<shard>\t<selector>`, as written by `--save-timings`.
fn parse_timings(contents: &str) -> BTreeMap<String, Timing> {
    contents
        .lines()
        .filter_map(|line| {
            let mut fields = line.splitn(3, '\t');
            let timing = (fields.next()?.parse().ok()?, fields.next()?.parse().ok()?);
            Some((fields.next()?.to_owned(), timing))
        })
        .collect()
}

/// Returns the 0-based shard of each selector.
///
/// A selector stays in the shard that ran it before, so a small change in the times
/// does not move tests. A selector with a time but no such shard goes to the shard with
/// the least time, longest first. A selector without a time goes to a shard chosen by
/// hash. Then tests move from the longest shard to the shortest shard until the longest
/// shard is within `SHARD_TOLERANCE_PERCENT` of the mean.
///
/// The result depends only on the arguments, so each shard job computes the same
/// assignment.
fn assign_shards(
    selectors: &[String],
    timings: &BTreeMap<String, Timing>,
    count: usize,
) -> Vec<usize> {
    let mut shards = selectors
        .iter()
        .map(|selector| {
            let mut hasher = DefaultHasher::new();
            selector.hash(&mut hasher);
            (hasher.finish() % count as u64) as usize
        })
        .collect::<Vec<_>>();

    // The time of each selector, or 0 if it has none.
    let mut millis = vec![0; selectors.len()];
    let mut loads = vec![0; count];
    let mut unplaced = Vec::new();
    for (i, selector) in selectors.iter().enumerate() {
        let Some(&(time, shard)) = timings.get(selector) else {
            continue;
        };
        millis[i] = time;
        if (1..=count).contains(&shard) {
            shards[i] = shard - 1;
            loads[shard - 1] += time;
        } else {
            unplaced.push(i);
        }
    }

    unplaced.sort_unstable_by(|&a, &b| millis[b].cmp(&millis[a]).then(a.cmp(&b)));
    for i in unplaced {
        let shard = (0..count).min_by_key(|&shard| loads[shard]).unwrap();
        shards[i] = shard;
        loads[shard] += millis[i];
    }

    let limit = loads.iter().sum::<u64>() * (100 + SHARD_TOLERANCE_PERCENT) / 100;
    loop {
        let longest = (0..count).max_by_key(|&shard| loads[shard]).unwrap();
        let shortest = (0..count).min_by_key(|&shard| loads[shard]).unwrap();
        if loads[longest] * count as u64 <= limit {
            break;
        }
        // The best test to move has half the difference between the two shards. A test
        // with the full difference or more does not make the longest shard shorter.
        let difference = loads[longest] - loads[shortest];
        let Some(i) = (0..selectors.len())
            .filter(|&i| shards[i] == longest && (1..difference).contains(&millis[i]))
            .min_by_key(|&i| (2 * millis[i]).abs_diff(difference))
        else {
            break;
        };
        shards[i] = shortest;
        loads[longest] -= millis[i];
        loads[shortest] += millis[i];
    }
    shards
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selectors() -> [String; 5] {
        ["a", "b", "c", "d", "new"].map(String::from)
    }

    #[test]
    fn shards_keep_the_previous_shard() {
        let timings = parse_timings("900\t1\ta\n500\t2\tb\n300\t2\tc\n50\t1\td\n700\t1\tgone\n");
        let shards = assign_shards(&selectors(), &timings, 2);
        assert_eq!(shards[..4], [0, 1, 1, 0]);
        assert!(shards[4] < 2);
    }

    #[test]
    fn shards_move_tests_from_a_long_shard() {
        let timings = parse_timings("900\t1\ta\n500\t1\tb\n300\t2\tc\n100\t1\td\n");
        let shards = assign_shards(&selectors(), &timings, 2);
        assert_eq!(shards[..4], [0, 1, 1, 1]);
    }

    #[test]
    fn shards_place_tests_from_a_removed_shard() {
        let timings = parse_timings("900\t3\ta\n500\t3\tb\n300\t3\tc\n100\t3\td\n");
        let shards = assign_shards(&selectors(), &timings, 2);
        assert_eq!(shards[..4], [0, 1, 1, 1]);
    }
}
