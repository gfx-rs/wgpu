use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    fs::{self, OpenOptions},
    io::{self, BufRead, Write as _},
};

use anyhow::{bail, ensure, Context, Result};
use pico_args::Arguments;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use xshell::Shell;

use super::find_odd_characters;

const DIRECTORY: &str = "changelog.d";
const CHANGELOG: &str = "CHANGELOG.md";
const UNRELEASED: &str = "\n## [Unreleased](changelog.d/)\n\n";
const REPOSITORY: &str = "gfx-rs/wgpu";

pub(super) const CATEGORIES: &str = "major, added, changes, bug-fixes, performance, documentation, dependency-updates, deno-webgpu, examples, testing";
pub(super) const AREAS: &str =
    "general, naga, validation, dx12, vulkan, metal, gles, webgpu, emscripten, hal";

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Category {
    Major,
    Added,
    Changes,
    BugFixes,
    Performance,
    Documentation,
    DependencyUpdates,
    DenoWebgpu,
    Examples,
    Testing,
}

impl Category {
    fn heading(self) -> &'static str {
        match self {
            Self::Major => "Major changes",
            Self::Added => "Added/New Features",
            Self::Changes => "Changes",
            Self::BugFixes => "Bug Fixes",
            Self::Performance => "Performance",
            Self::Documentation => "Documentation",
            Self::DependencyUpdates => "Dependency Updates",
            Self::DenoWebgpu => "deno_webgpu",
            Self::Examples => "Examples",
            Self::Testing => "Testing/Internal",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Area {
    General,
    Naga,
    Validation,
    Dx12,
    Vulkan,
    Metal,
    Gles,
    Webgpu,
    Emscripten,
    Hal,
}

impl Area {
    fn heading(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::Naga => "naga",
            Self::Validation => "Validation",
            Self::Dx12 => "DX12",
            Self::Vulkan => "Vulkan",
            Self::Metal => "Metal",
            Self::Gles => "GLES",
            Self::Webgpu => "WebGPU",
            Self::Emscripten => "Emscripten",
            Self::Hal => "Hal",
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FrontMatter {
    category: Category,
    #[serde(skip_serializing_if = "Option::is_none")]
    area: Option<Area>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pr: Option<OneOrMany<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    author: Option<OneOrMany<String>>,
}

/// A TOML value that is either one item or an array of items.
#[derive(Deserialize, Serialize)]
#[serde(untagged, expecting = "expected one value or an array of values")]
enum OneOrMany<T> {
    One(T),
    Many(Vec<T>),
}

impl<T> OneOrMany<T> {
    fn as_slice(&self) -> &[T] {
        match self {
            Self::One(value) => std::slice::from_ref(value),
            Self::Many(values) => values,
        }
    }
}

impl FrontMatter {
    fn prs(&self) -> Option<&[u64]> {
        self.pr.as_ref().map(OneOrMany::as_slice)
    }

    fn authors(&self) -> Option<&[String]> {
        self.author.as_ref().map(OneOrMany::as_slice)
    }
}

struct Fragment {
    name: String,
    metadata: FrontMatter,
    body: String,
    commit: Option<String>,
}

impl Fragment {
    fn read(shell: &Shell, name: String) -> Result<Self> {
        let path = shell.current_dir().join(DIRECTORY).join(&name);
        let read = || -> Result<_> {
            ensure!(
                path.symlink_metadata()?.file_type().is_file(),
                "expected a regular Markdown file"
            );
            let text = fs::read_to_string(&path)?;
            if let Some(character) = find_odd_characters(&text).first() {
                bail!("odd character {character}");
            }

            let text = text.replace("\r\n", "\n");
            let header_and_body = text
                .strip_prefix("+++\n")
                .context("expected TOML front matter starting with `+++`")?;
            let (header, body) = header_and_body
                .split_once("\n+++\n")
                .context("expected a closing `+++` on its own line")?;
            let metadata: FrontMatter = toml::from_str(header)?;
            let body = body.trim_matches('\n');
            ensure!(
                !body.trim().is_empty(),
                "write the entry after the closing `+++`"
            );
            if metadata.category == Category::Major {
                ensure!(
                    body.lines().next().is_some_and(|line| {
                        line.strip_prefix("#### ")
                            .is_some_and(|title| !title.trim().is_empty())
                    }),
                    "a major entry must start with a `####` heading"
                );
                ensure!(metadata.area.is_none(), "omit `area` for a major change");
            } else {
                ensure!(metadata.area.is_some(), "missing `area`");
            }
            if let Some(prs) = metadata.prs() {
                ensure!(
                    !prs.is_empty() && !prs.contains(&0),
                    "`pr` must hold positive PR numbers"
                );
            }
            if let Some(authors) = metadata.authors() {
                ensure!(
                    !authors.is_empty()
                        && authors
                            .iter()
                            .all(|author| !author.is_empty() && !author.starts_with('@')),
                    "`author` must hold GitHub usernames without the `@` prefix"
                );
            }
            Ok(Self {
                name,
                metadata,
                body: body.to_owned(),
                commit: None,
            })
        };
        read().with_context(|| format!("invalid fragment {}", path.display()))
    }
}

pub(super) fn new(
    shell: &Shell,
    mut args: Arguments,
    mut input: impl BufRead,
    mut prompts: impl io::Write,
) -> Result<()> {
    let category = args.opt_value_from_str("--category")?;
    let area: Option<String> = args.opt_value_from_str("--area")?;
    let slug = args.opt_value_from_str("--slug")?;
    let entry = args.opt_value_from_str("--entry")?;
    ensure!(
        args.finish().is_empty(),
        "expected new [--category <category>] [--area <area>] [--slug <slug>] [--entry <entry>]"
    );
    let category: Category = parse_or_prompt(
        &mut input,
        &mut prompts,
        category,
        "Category",
        &format!(" ({CATEGORIES})"),
        parse_choice,
    )?;
    let area = if category == Category::Major {
        ensure!(area.is_none(), "omit `--area` for a major change");
        None
    } else {
        Some(parse_or_prompt(
            &mut input,
            &mut prompts,
            area,
            "Area",
            &format!(" ({AREAS}) [general]"),
            |value| parse_choice(if value.is_empty() { "general" } else { value }),
        )?)
    };
    let directory = shell.current_dir().join(DIRECTORY);
    let name = parse_or_prompt(&mut input, &mut prompts, slug, "Slug", "", |slug| {
        let name = fragment_name(slug)?;
        ensure!(
            directory.join(&name).symlink_metadata().is_err(),
            "{DIRECTORY}/{name} already exists"
        );
        Ok(name)
    })?;
    let metadata = FrontMatter {
        category,
        area,
        pr: None,
        author: None,
    };
    let header = toml::to_string(&metadata)?;
    let (label, prefix) = if category == Category::Major {
        ("Heading", "#### ")
    } else {
        ("Entry", "")
    };
    let entry = parse_or_prompt(&mut input, &mut prompts, entry, label, "", |entry| {
        ensure!(!entry.trim().is_empty(), "enter the text");
        Ok(entry.trim().to_owned())
    })?;
    fs::create_dir_all(&directory)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join(&name))
        .with_context(|| format!("could not create {DIRECTORY}/{name}"))?;
    writeln!(file, "+++\n{header}+++\n\n{prefix}{entry}")?;
    println!("{DIRECTORY}/{name}");
    Ok(())
}

fn parse_choice<T: DeserializeOwned>(value: &str) -> Result<T> {
    toml::Value::String(value.to_owned())
        .try_into()
        .with_context(|| format!("unknown value `{value}`"))
}

fn parse_or_prompt<T>(
    input: &mut impl BufRead,
    prompts: &mut impl io::Write,
    value: Option<String>,
    name: &str,
    choices: &str,
    parse: impl Fn(&str) -> Result<T>,
) -> Result<T> {
    if let Some(value) = value {
        return parse(&value);
    }
    let mut line = String::new();
    write!(prompts, "{name}{choices}: ")?;
    loop {
        prompts.flush()?;
        line.clear();
        ensure!(input.read_line(&mut line)? != 0, "missing input for {name}");
        match parse(line.trim()) {
            Ok(value) => return Ok(value),
            Err(error) => write!(prompts, "{error}\n{name}: ")?,
        }
    }
}

fn fragment_name(slug: &str) -> Result<String> {
    ensure!(
        !slug.is_empty()
            && slug
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b".-_".contains(&byte)),
        "use only letters, digits, `.`, `-`, and `_` in a slug"
    );
    ensure!(!slug.eq_ignore_ascii_case("README"), "README is reserved");
    Ok(format!("{slug}.md"))
}

/// Accepts a slug or the path of its fragment.
fn slug_argument(argument: &str) -> &str {
    argument
        .strip_prefix("changelog.d/")
        .and_then(|path| path.strip_suffix(".md"))
        .unwrap_or(argument)
}

pub(super) fn edit(shell: &Shell, mut args: Arguments) -> Result<()> {
    let slug: String = args.free_from_str()?;
    ensure!(args.finish().is_empty(), "expected edit <slug>");
    let name = fragment_name(slug_argument(&slug))?;
    let path = shell.current_dir().join(DIRECTORY).join(&name);
    ensure!(
        path.is_file(),
        "{DIRECTORY}/{name} does not exist; use `new` to create it"
    );
    let editor = ["VISUAL", "EDITOR"]
        .into_iter()
        .find_map(|variable| {
            std::env::var(variable)
                .ok()
                .filter(|value| !value.is_empty())
        })
        .unwrap_or_else(|| if cfg!(windows) { "notepad" } else { "vi" }.to_owned());
    // The value can have arguments, so a shell must split it.
    #[cfg(windows)]
    let mut command = {
        use std::os::windows::process::CommandExt as _;
        let mut command = std::process::Command::new("cmd");
        command
            .args(["/S", "/C"])
            .raw_arg(format!("\"{editor} \"{}\"\"", path.display()));
        command
    };
    #[cfg(not(windows))]
    let mut command = {
        let mut command = std::process::Command::new("sh");
        command
            .args(["-c", &format!("{editor} \"$1\""), "sh"])
            .arg(&path);
        command
    };
    let status = command
        .status()
        .with_context(|| format!("could not run the editor `{editor}`"))?;
    ensure!(status.success(), "the editor `{editor}` failed: {status}");
    Fragment::read(shell, name)?;
    Ok(())
}

pub(super) fn preview(shell: &Shell, mut args: Arguments) -> Result<()> {
    let trunk: Option<String> = args.opt_value_from_str("--trunk")?;
    let slugs = args.contains("--slugs");
    let slug: Option<String> = args.opt_free_from_str()?;
    ensure!(
        args.finish().is_empty(),
        "expected preview [<slug>] [--slugs] [--trunk <ref>]"
    );
    let fragments = if let Some(slug) = slug {
        ensure!(trunk.is_none(), "--trunk is only used for a full preview");
        vec![Fragment::read(shell, fragment_name(slug_argument(&slug))?)?]
    } else {
        ordered_fragments(shell, trunk.as_deref().unwrap_or("trunk"))?
    };

    let credits = Credits::fetch(shell, &fragments)
        .inspect_err(|error| eprintln!("warning: {error:#}; showing placeholders"))
        .ok();
    let body = render(&fragments, |fragment| {
        let metadata = &fragment.metadata;
        let resolved = credits
            .as_ref()
            .map(|credits| resolve_credit(fragment, credits));
        let mut credit = match resolved {
            Some(Ok(credit)) => credit,
            Some(Err(error)) => {
                // Do not warn for a fragment that is not on trunk and has no `pr`.
                if metadata.prs().is_some() || fragment.commit.is_some() {
                    eprintln!("warning: {DIRECTORY}/{}: {error:#}", fragment.name);
                }
                credit(metadata.prs(), metadata.authors())
            }
            None => credit(metadata.prs(), metadata.authors()),
        };
        if slugs {
            write!(credit, " [{}]", fragment.name.trim_end_matches(".md")).unwrap();
        }
        Ok(credit)
    })?;
    print!("## Unreleased\n\n{body}");
    Ok(())
}

pub(super) fn check(shell: &Shell, mut args: Arguments) -> Result<()> {
    let allow_released_changes = args.contains("--allow-released-changes");
    let base: Option<String> = args.opt_free_from_str()?;
    ensure!(
        args.finish().is_empty(),
        "expected check [<base-ref>] [--allow-released-changes]"
    );
    read_fragments(shell)?;
    let changelog = shell.read_file(CHANGELOG)?.replace("\r\n", "\n");
    if let Some(character) = find_odd_characters(&changelog).first() {
        bail!("odd character in {CHANGELOG} {character}");
    }
    unreleased_offset(&changelog)?;
    if !allow_released_changes {
        let base = shell
            .cmd("git")
            .args([
                "merge-base",
                "--",
                base.as_deref().unwrap_or("trunk"),
                "HEAD",
            ])
            .read()
            .context("could not find the changelog merge base")?;
        let diff = shell
            .cmd("git")
            .args(["diff", "--name-only", &base, "--", CHANGELOG])
            .read()?;
        ensure!(
            diff.is_empty(),
            "add unreleased entries as fragments, see {DIRECTORY}/README.md; other changes to {CHANGELOG} require the 'changelog: released entry changed' label"
        );
    }
    Ok(())
}

fn read_fragments(shell: &Shell) -> Result<Vec<Fragment>> {
    let mut fragments = Vec::new();
    for path in fs::read_dir(shell.current_dir().join(DIRECTORY))? {
        let path = path?.path();
        if path.extension().is_some_and(|ext| ext == "md") {
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .context("fragment filename must be UTF-8")?;
            if !name.eq_ignore_ascii_case("README.md") {
                fragments.push(Fragment::read(shell, name.to_owned())?);
            }
        }
    }
    Ok(fragments)
}

fn ordered_fragments(shell: &Shell, trunk: &str) -> Result<Vec<Fragment>> {
    let mut fragments = read_fragments(shell)?;
    if fragments.is_empty() {
        return Ok(fragments);
    }

    let history = shell
        .cmd("git")
        .args([
            "log",
            "--first-parent",
            "--diff-merges=first-parent",
            "--reverse",
            "--no-renames",
            "--diff-filter=A",
            "--format=%x00%H",
            "--name-only",
            "-z",
            "--end-of-options",
            trunk,
            "--",
            "changelog.d/",
        ])
        .read()
        .with_context(|| {
            format!("could not read fragment history from {trunk}; use --trunk <ref>")
        })?;

    let names: BTreeSet<_> = fragments
        .iter()
        .map(|fragment| fragment.name.as_str())
        .collect();
    let mut additions = BTreeMap::new();
    for (index, record) in history.trim_matches('\0').split("\0\0").enumerate() {
        let Some((commit, paths)) = record.split_once("\0\n") else {
            continue;
        };
        for path in paths.split('\0') {
            if let Some(name) = path
                .strip_prefix("changelog.d/")
                .filter(|name| names.contains(name))
            {
                // A reused slug keeps its latest addition.
                additions.insert(name, (index, commit));
            }
        }
    }
    fragments.sort_by(|a, b| {
        let order = |fragment: &Fragment| {
            additions
                .get(fragment.name.as_str())
                .map_or(usize::MAX, |(index, _)| *index)
        };
        order(a).cmp(&order(b)).then_with(|| a.name.cmp(&b.name))
    });
    for fragment in &mut fragments {
        fragment.commit = additions
            .get(fragment.name.as_str())
            .map(|(_, commit)| (*commit).to_owned());
    }
    Ok(fragments)
}

fn credit(prs: Option<&[u64]>, authors: Option<&[String]>) -> String {
    let prs = prs.map_or_else(
        || "*PR link*".to_owned(),
        |prs| {
            prs.iter()
                .map(|pr| format!("[#{pr}](https://github.com/{REPOSITORY}/pull/{pr})"))
                .collect::<Vec<_>>()
                .join(", ")
        },
    );
    let authors = authors.map_or_else(
        || "*PR author*".to_owned(),
        |authors| {
            authors
                .iter()
                .map(|author| format!("@{author}"))
                .collect::<Vec<_>>()
                .join(", ")
        },
    );
    format!("By {authors} in {prs}.")
}

fn render(
    fragments: &[Fragment],
    mut credit_for: impl FnMut(&Fragment) -> Result<String>,
) -> Result<String> {
    let mut fragments: Vec<_> = fragments.iter().collect();
    fragments.sort_by_key(|fragment| (fragment.metadata.category, fragment.metadata.area));

    let mut output = String::new();
    let mut category = None;
    let mut area = None;
    for fragment in fragments {
        let next_category = fragment.metadata.category;
        let next_area = fragment.metadata.area;
        // A heading after a list item needs a blank line.
        if (category, area) != (Some(next_category), next_area)
            && !output.is_empty()
            && !output.ends_with("\n\n")
        {
            output.push('\n');
        }
        if category != Some(next_category) {
            writeln!(output, "### {}\n", next_category.heading()).unwrap();
            category = Some(next_category);
            area = None;
        }
        if let Some(next_area) = next_area.filter(|next| area != Some(*next)) {
            writeln!(output, "#### {}\n", next_area.heading()).unwrap();
            area = Some(next_area);
        }
        let credit = credit_for(fragment)
            .with_context(|| format!("could not attribute {DIRECTORY}/{}", fragment.name))?;
        if next_category == Category::Major {
            writeln!(output, "{}\n\n{credit}\n", fragment.body).unwrap();
        } else if let Some((first, rest)) = fragment.body.split_once('\n') {
            writeln!(output, "- {first}").unwrap();
            for line in rest.lines() {
                if line.is_empty() {
                    output.push('\n');
                } else {
                    writeln!(output, "  {line}").unwrap();
                }
            }
            writeln!(output, "\n  {credit}\n").unwrap();
        } else {
            writeln!(output, "- {} {credit}", fragment.body).unwrap();
        }
    }
    while output.ends_with("\n\n") {
        output.pop();
    }
    Ok(output)
}

/// Credit data from GitHub.
#[derive(Debug, Default)]
struct Credits {
    /// The merged trunk PRs that contain each commit, as number and author.
    pulls: BTreeMap<String, Vec<(u64, String)>>,
    /// The author of each PR.
    authors: BTreeMap<u64, String>,
}

impl Credits {
    /// Gets the credit that `fragments` do not set, with one GraphQL query.
    fn fetch(shell: &Shell, fragments: &[Fragment]) -> Result<Self> {
        let mut commits = BTreeSet::new();
        let mut prs = BTreeSet::new();
        for fragment in fragments {
            let metadata = &fragment.metadata;
            // Keep in sync with `resolve_credit`.
            match (metadata.prs(), metadata.authors()) {
                (Some(_), Some(_)) => {}
                (Some(fragment_prs), None) => prs.extend(fragment_prs.iter().copied()),
                (None, _) => commits.extend(fragment.commit.as_deref()),
            }
        }
        if commits.is_empty() && prs.is_empty() {
            return Ok(Self::default());
        }

        let (owner, name) = REPOSITORY.split_once('/').unwrap();
        let mut query = format!("query {{ repository(owner: \"{owner}\", name: \"{name}\") {{");
        for commit in &commits {
            write!(
                query,
                " c{commit}: object(oid: \"{commit}\") {{ ... on Commit {{ associatedPullRequests(first: 100) {{ nodes {{ number merged baseRefName baseRepository {{ nameWithOwner }} author {{ login __typename }} }} }} }} }}"
            )
            .unwrap();
        }
        for pr in &prs {
            write!(
                query,
                " p{pr}: pullRequest(number: {pr}) {{ author {{ login __typename }} }}"
            )
            .unwrap();
        }
        query.push_str(" } }");
        // gh fails when one node is missing, but the other nodes are still valid.
        let output = shell
            .cmd("gh")
            .args(["api", "graphql", "--hostname", "github.com", "--input", "-"])
            .stdin(serde_json::json!({ "query": query }).to_string())
            .quiet()
            .ignore_status()
            .read()?;
        let response = serde_json::from_str(&output).context("GitHub credit lookup failed")?;
        Self::parse(&commits, &prs, &response)
    }

    /// Reads a GraphQL response from `fetch`. A missing node gives no entry.
    fn parse(
        commits: &BTreeSet<&str>,
        prs: &BTreeSet<u64>,
        response: &serde_json::Value,
    ) -> Result<Self> {
        let repository = &response["data"]["repository"];
        ensure!(
            repository.is_object(),
            "GitHub credit lookup failed: {}",
            response["errors"]
        );
        let login = |item: &serde_json::Value| {
            let author = &item["author"];
            // GitHub shows a deleted account as `ghost`.
            let login = author["login"].as_str().unwrap_or("ghost");
            if author["__typename"] == "Bot" {
                format!("{login}[bot]")
            } else {
                login.to_owned()
            }
        };

        let mut credits = Self::default();
        for &commit in commits {
            let Some(nodes) =
                repository[format!("c{commit}")]["associatedPullRequests"]["nodes"].as_array()
            else {
                continue;
            };
            let pulls = nodes
                .iter()
                .filter(|pull| {
                    pull["merged"] == true
                        && pull["baseRefName"] == "trunk"
                        && pull["baseRepository"]["nameWithOwner"] == REPOSITORY
                })
                .filter_map(|pull| Some((pull["number"].as_u64()?, login(pull))))
                .collect();
            credits.pulls.insert(commit.to_owned(), pulls);
        }
        for &pr in prs {
            let node = &repository[format!("p{pr}")];
            if node.is_object() {
                credits.authors.insert(pr, login(node));
            }
        }
        Ok(credits)
    }
}

fn resolve_credit(fragment: &Fragment, credits: &Credits) -> Result<String> {
    let metadata = &fragment.metadata;
    let (prs, pull_author) = match metadata.prs() {
        Some(prs) => (prs.to_vec(), None),
        None => {
            let commit = fragment
                .commit
                .as_deref()
                .context("not found on trunk; update your trunk ref or set `pr`")?;
            let pulls = credits
                .pulls
                .get(commit)
                .with_context(|| format!("commit {commit} not found on GitHub"))?;
            let [(number, author)] = pulls.as_slice() else {
                bail!(
                    "found {} merged trunk PRs for {commit}; set `pr` and `author`",
                    pulls.len()
                );
            };
            (vec![*number], Some(author.clone()))
        }
    };
    let authors = match (metadata.authors(), pull_author) {
        (Some(authors), _) => authors.to_vec(),
        (None, Some(author)) => vec![author],
        (None, None) => {
            let mut authors = Vec::new();
            for pr in &prs {
                let author = credits
                    .authors
                    .get(pr)
                    .with_context(|| format!("no author found for PR #{pr}"))?;
                if !authors.contains(author) {
                    authors.push(author.clone());
                }
            }
            authors
        }
    };
    Ok(credit(Some(&prs), Some(&authors)))
}

/// Returns the offset in `changelog` of the end of the empty Unreleased section.
fn unreleased_offset(changelog: &str) -> Result<usize> {
    let offset = changelog
        .find(UNRELEASED)
        .map(|start| start + UNRELEASED.len())
        .with_context(|| format!("could not find the Unreleased heading in {CHANGELOG}"))?;
    ensure!(
        changelog[offset..].starts_with("## "),
        "move the entries under Unreleased in {CHANGELOG} into fragments"
    );
    Ok(offset)
}

/// Returns the offset in `changelog` where the section for `version` goes.
fn release_offset(changelog: &str, version: &str) -> Result<usize> {
    let offset = unreleased_offset(changelog)?;
    ensure!(
        !changelog[offset..].lines().any(|line| {
            line.strip_prefix("## ")
                .and_then(|heading| heading.split_ascii_whitespace().next())
                == Some(version)
        }),
        "{version} already exists in {CHANGELOG}"
    );
    Ok(offset)
}

pub(super) fn release(shell: &Shell, mut args: Arguments) -> Result<()> {
    let trunk: Option<String> = args.opt_value_from_str("--trunk")?;
    let version: String = args.free_from_str()?;
    ensure!(args.finish().is_empty(), "expected release <vX.Y.Z>");
    let version_pattern =
        regex_lite::Regex::new(r"\Av(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\z").unwrap();
    ensure!(
        version_pattern.is_match(&version),
        "expected a release version in the form vX.Y.Z"
    );

    let mut changelog = shell.read_file(CHANGELOG)?.replace("\r\n", "\n");
    let offset = release_offset(&changelog, &version)?;
    let status = shell
        .cmd("git")
        .args(["status", "--porcelain", "--untracked-files=all", "--"])
        .args([CHANGELOG, DIRECTORY])
        .read()?;
    ensure!(
        status.is_empty(),
        "commit changes to {CHANGELOG} and {DIRECTORY}/ before running release"
    );
    let fragments = ordered_fragments(shell, trunk.as_deref().unwrap_or("trunk"))?;
    let credits = Credits::fetch(shell, &fragments)?;
    let body = render(&fragments, |fragment| resolve_credit(fragment, &credits))?;
    let date = jiff::Timestamp::now()
        .to_zoned_datetime(jiff::tz::TimeZone::UTC)
        .date();
    let section = if body.is_empty() {
        format!("## {version} ({date})\n\n")
    } else {
        format!("## {version} ({date})\n\n{body}\n")
    };
    changelog.insert_str(offset, &section);
    shell.write_file(CHANGELOG, &changelog)?;

    let root = shell.current_dir();
    for fragment in &fragments {
        let path = root.join(DIRECTORY).join(&fragment.name);
        fs::remove_file(&path).with_context(|| {
            format!(
            "{CHANGELOG} was updated; remove the released fragments that remain, starting with {}",
            path.display()
        )
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Arguments {
        Arguments::from_vec(values.iter().map(Into::into).collect())
    }

    #[test]
    fn preview_an_untracked_fragment() -> Result<()> {
        let shell = Shell::new()?;
        let directory = shell.create_temp_dir()?;
        shell.change_dir(directory.path());

        new(
            &shell,
            args(&[
                "--category",
                "bug-fixes",
                "--area",
                "general",
                "--slug",
                "example",
                "--entry",
                "Fix the example.",
            ]),
            io::empty(),
            io::sink(),
        )?;
        assert!(new(
            &shell,
            args(&["--category", "major", "--slug", "example"]),
            io::empty(),
            io::sink()
        )
        .is_err());
        let header = "+++\ncategory = \"bug-fixes\"\narea = \"general\"\n+++\n\n";
        assert_eq!(
            shell.read_file("changelog.d/example.md")?,
            format!("{header}Fix the example.\n")
        );

        shell.write_file(
            "changelog.d/example.md",
            format!("{header}Fix the example.\n\n```rust\nexample();\n```\n"),
        )?;
        preview(&shell, args(&["changelog.d/example.md"]))?;

        let fragment = Fragment::read(&shell, "example.md".into())?;
        assert_eq!(
            render(&[fragment], |_| Ok(credit(None, None)))?,
            "### Bug Fixes\n\n#### General\n\n- Fix the example.\n\n  ```rust\n  example();\n  ```\n\n  By *PR author* in *PR link*.\n"
        );
        Ok(())
    }

    #[test]
    fn new_retries_invalid_prompt_answers() -> Result<()> {
        let shell = Shell::new()?;
        let directory = shell.create_temp_dir()?;
        shell.change_dir(directory.path());
        shell.create_dir(DIRECTORY)?;
        shell.write_file("changelog.d/taken.md", "Existing fragment.")?;

        let mut prompts = Vec::new();
        new(
            &shell,
            args(&[]),
            &b"unknown\nadded\nunknown\n\n../invalid\ntaken\nexample\n\nAdd it.\n"[..],
            &mut prompts,
        )?;
        let prompts = String::from_utf8(prompts)?;
        assert_eq!(prompts.matches("Slug:").count(), 3);
        assert_eq!(prompts.matches("Category").count(), 2);
        assert_eq!(prompts.matches("Area").count(), 2);
        assert_eq!(prompts.matches("major").count(), 1);
        assert_eq!(prompts.matches("general").count(), 2);
        assert_eq!(prompts.matches("Entry:").count(), 2);
        assert_eq!(
            shell.read_file("changelog.d/example.md")?,
            "+++\ncategory = \"added\"\narea = \"general\"\n+++\n\nAdd it.\n"
        );
        assert_eq!(
            shell.read_file("changelog.d/taken.md")?,
            "Existing fragment."
        );
        Ok(())
    }

    #[test]
    fn new_prompts_only_for_missing_arguments() -> Result<()> {
        let shell = Shell::new()?;
        let directory = shell.create_temp_dir()?;
        shell.change_dir(directory.path());

        let mut prompts = Vec::new();
        new(
            &shell,
            args(&["--category", "major"]),
            &b"breaking\nBreak it\n"[..],
            &mut prompts,
        )?;
        assert_eq!(String::from_utf8(prompts)?, "Slug: Heading: ");
        assert_eq!(
            shell.read_file("changelog.d/breaking.md")?,
            "+++\ncategory = \"major\"\n+++\n\n#### Break it\n"
        );

        let error = new(
            &shell,
            args(&["--category", "added"]),
            io::empty(),
            io::sink(),
        )
        .unwrap_err();
        assert!(error.to_string().starts_with("missing input for Area"));
        assert_eq!(shell.read_dir(DIRECTORY)?.len(), 1);
        Ok(())
    }

    #[test]
    fn rejects_invalid_fragments() -> Result<()> {
        let shell = Shell::new()?;
        let directory = shell.create_temp_dir()?;
        shell.change_dir(directory.path());
        shell.create_dir(DIRECTORY)?;

        for (text, error) in [
            (
                "+++\ncategory = \"changed\"\n+++\n\nEntry.",
                "unknown variant",
            ),
            (
                "+++\ncategory = \"changes\"\n+++\n\nEntry.",
                "missing `area`",
            ),
            (
                "+++\ncategory = \"changes\"\narea = \"other\"\n+++\n\nEntry.",
                "unknown variant",
            ),
            (
                "+++\ncategory = \"major\"\nextra = 2\n+++\n\n#### Entry",
                "unknown field",
            ),
            (
                "+++\ncategory = \"major\"\narea = \"metal\"\n+++\n\n#### Entry",
                "omit `area`",
            ),
            (
                "+++\ncategory = \"major\"\n+++\n\nEntry.",
                "must start with a",
            ),
            (
                "+++\ncategory = \"major\"\n+++\n\n#### Bad\u{200b}character",
                "odd character",
            ),
            ("+++\ncategory = \"major\"\n", "expected a closing"),
            (
                "+++\ncategory = \"major\"\npr = 0\n+++\n\n#### Entry",
                "positive PR numbers",
            ),
            (
                "+++\ncategory = \"major\"\npr = \"1\"\n+++\n\n#### Entry",
                "expected one value or an array of values",
            ),
            (
                "+++\ncategory = \"major\"\nauthor = [\"@name\"]\n+++\n\n#### Entry",
                "without the `@` prefix",
            ),
        ] {
            shell.write_file("changelog.d/example.md", text)?;
            let result = check(&shell, args(&["--allow-released-changes"])).unwrap_err();
            assert!(format!("{result:#}").contains(error), "{result:#}");
        }
        Ok(())
    }

    #[test]
    fn renders_tight_lists() -> Result<()> {
        let shell = Shell::new()?;
        let directory = shell.create_temp_dir()?;
        shell.change_dir(directory.path());
        shell.create_dir(DIRECTORY)?;

        let mut fragments = Vec::new();
        for (name, area, body) in [
            ("a.md", "naga", "First."),
            ("b.md", "naga", "Second."),
            ("c.md", "vulkan", "Third.\n\nMore."),
            ("d.md", "vulkan", "Fourth."),
        ] {
            shell.write_file(
                format!("changelog.d/{name}"),
                format!("+++\ncategory = \"added\"\narea = \"{area}\"\n+++\n\n{body}"),
            )?;
            fragments.push(Fragment::read(&shell, name.into())?);
        }
        assert_eq!(
            render(&fragments, |_| Ok("By x.".into()))?,
            "### Added/New Features\n\n#### naga\n\n- First. By x.\n- Second. By x.\n\n#### Vulkan\n\n- Third.\n\n  More.\n\n  By x.\n\n- Fourth. By x.\n"
        );
        Ok(())
    }

    #[test]
    fn resolves_credit_from_github_data() {
        let fragment = |pr: Option<&[u64]>, author: Option<&str>, commit: Option<&str>| Fragment {
            name: "example.md".into(),
            metadata: FrontMatter {
                category: Category::Added,
                area: Some(Area::General),
                pr: pr.map(|prs| OneOrMany::Many(prs.to_vec())),
                author: author.map(|author| OneOrMany::One(author.into())),
            },
            body: "Entry.".into(),
            commit: commit.map(Into::into),
        };
        let credits = Credits {
            pulls: BTreeMap::from([
                ("one".into(), vec![(1, "first".into())]),
                (
                    "two".into(),
                    vec![(1, "first".into()), (2, "second".into())],
                ),
                ("zero".into(), Vec::new()),
            ]),
            authors: BTreeMap::from([(1, "first".into()), (2, "first".into())]),
        };
        let link = |pr| format!("[#{pr}](https://github.com/gfx-rs/wgpu/pull/{pr})");

        let resolve = |fragment| resolve_credit(&fragment, &credits);
        assert_eq!(
            resolve(fragment(None, None, Some("one"))).unwrap(),
            format!("By @first in {}.", link(1))
        );
        assert_eq!(
            resolve(fragment(None, Some("other"), Some("one"))).unwrap(),
            format!("By @other in {}.", link(1))
        );
        assert_eq!(
            resolve(fragment(Some(&[1, 2]), None, None)).unwrap(),
            format!("By @first in {}, {}.", link(1), link(2))
        );
        assert_eq!(
            resolve(fragment(Some(&[3]), Some("other"), None)).unwrap(),
            format!("By @other in {}.", link(3))
        );
        for (fragment, error) in [
            (fragment(None, None, None), "not found on trunk"),
            (
                fragment(None, None, Some("two")),
                "found 2 merged trunk PRs",
            ),
            (
                fragment(None, None, Some("zero")),
                "found 0 merged trunk PRs",
            ),
            (fragment(None, None, Some("none")), "not found on GitHub"),
            (
                fragment(Some(&[3]), None, None),
                "no author found for PR #3",
            ),
        ] {
            let result = resolve(fragment).unwrap_err();
            assert!(format!("{result:#}").contains(error), "{result:#}");
        }
    }

    #[test]
    fn parses_github_response() -> Result<()> {
        let pull = |number: u64, merged: bool, base: &str| {
            serde_json::json!({
                "number": number,
                "merged": merged,
                "baseRefName": base,
                "baseRepository": { "nameWithOwner": REPOSITORY },
                "author": { "login": "first", "__typename": "User" },
            })
        };
        let response = serde_json::json!({
            "data": { "repository": {
                "cone": { "associatedPullRequests": { "nodes": [
                    pull(1, true, "trunk"),
                    pull(2, false, "trunk"),
                    pull(3, true, "v1"),
                ] } },
                "cmissing": null,
                "p4": { "author": { "login": "renovate", "__typename": "Bot" } },
                "p5": { "author": null },
                "p6": null,
            } },
            "errors": [{ "type": "NOT_FOUND" }],
        });
        let credits = Credits::parse(
            &BTreeSet::from(["one", "missing"]),
            &BTreeSet::from([4, 5, 6]),
            &response,
        )?;
        assert_eq!(
            credits.pulls,
            BTreeMap::from([("one".into(), vec![(1, "first".into())])])
        );
        assert_eq!(
            credits.authors,
            BTreeMap::from([(4, "renovate[bot]".into()), (5, "ghost".into())])
        );

        let response = serde_json::json!({ "data": null, "errors": [{ "type": "FORBIDDEN" }] });
        let error = Credits::parse(&BTreeSet::new(), &BTreeSet::new(), &response).unwrap_err();
        assert!(error.to_string().contains("FORBIDDEN"), "{error}");
        Ok(())
    }

    #[test]
    fn credits_one_or_many_prs_and_authors() -> Result<()> {
        let shell = Shell::new()?;
        let directory = shell.create_temp_dir()?;
        shell.change_dir(directory.path());
        shell.create_dir(DIRECTORY)?;

        for (keys, expected) in [
            (
                "pr = 1\nauthor = \"name\"",
                "By @name in [#1](https://github.com/gfx-rs/wgpu/pull/1).",
            ),
            (
                "pr = [1, 2]\nauthor = [\"first\", \"second\"]",
                "By @first, @second in [#1](https://github.com/gfx-rs/wgpu/pull/1), [#2](https://github.com/gfx-rs/wgpu/pull/2).",
            ),
        ] {
            shell.write_file(
                "changelog.d/example.md",
                format!("+++\ncategory = \"major\"\n{keys}\n+++\n\n#### Entry"),
            )?;
            let metadata = Fragment::read(&shell, "example.md".into())?.metadata;
            assert_eq!(credit(metadata.prs(), metadata.authors()), expected);
        }
        Ok(())
    }

    #[test]
    fn releases_backported_fragments_in_trunk_order() -> Result<()> {
        let shell = Shell::new()?;
        let directory = shell.create_temp_dir()?;
        shell.change_dir(directory.path());
        shell.write_file("gitconfig", "")?;
        shell.set_var("GIT_CONFIG_GLOBAL", directory.path().join("gitconfig"));
        shell.set_var("GIT_CONFIG_NOSYSTEM", "1");
        shell.set_var("GIT_AUTHOR_NAME", "Test");
        shell.set_var("GIT_AUTHOR_EMAIL", "test@example.com");
        shell.set_var("GIT_COMMITTER_NAME", "Test");
        shell.set_var("GIT_COMMITTER_EMAIL", "test@example.com");
        let git = |args: &[&str]| shell.cmd("git").args(args).quiet().read();

        git(&["init", "--initial-branch=trunk"])?;
        let history = "## v1.0.0 (2026-01-01)\n\nPublished notes.\n";
        let changelog = format!("# Change Log\n{UNRELEASED}{history}");
        shell.write_file(CHANGELOG, &changelog)?;
        shell.create_dir(DIRECTORY)?;
        shell.write_file("changelog.d/README.md", "Instructions.")?;
        git(&["add", CHANGELOG, DIRECTORY])?;
        git(&["commit", "-m", "Cut over"])?;
        git(&["branch", "v1"])?;

        let header = "+++\ncategory = \"added\"\narea = \"metal\"\npr = [1, 2]\nauthor = [\"first-author\", \"second-author\"]\n+++\n\n";
        shell.write_file("changelog.d/z.md", format!("{header}Released entry."))?;
        git(&["add", DIRECTORY])?;
        git(&["commit", "-m", "Add released entry"])?;
        git(&["rm", "changelog.d/z.md"])?;
        git(&["commit", "-m", "Release entry"])?;
        shell.write_file("changelog.d/z.md", format!("{header}First entry."))?;
        git(&["add", DIRECTORY])?;
        git(&["commit", "-m", "Add first entry"])?;
        let first = git(&["rev-parse", "HEAD"])?;

        git(&["switch", "-c", "topic"])?;
        shell.write_file("changelog.d/a.md", format!("{header}Second entry."))?;
        git(&["add", DIRECTORY])?;
        git(&["commit", "-m", "Add second entry"])?;
        git(&["switch", "trunk"])?;
        git(&["merge", "--no-ff", "--no-edit", "topic"])?;
        let second = git(&["rev-parse", "HEAD"])?;

        git(&["switch", "v1"])?;
        git(&["cherry-pick", "-m", "1", &second])?;
        git(&["cherry-pick", &first])?;
        shell.write_file("changelog.d/branch.md", format!("{header}Branch entry."))?;
        git(&["add", DIRECTORY])?;
        git(&["commit", "-m", "Add branch entry"])?;
        let fragments = ordered_fragments(&shell, "trunk")?;
        assert_eq!(fragments[0].commit.as_deref(), Some(first.as_str()));
        assert_eq!(fragments[1].commit.as_deref(), Some(second.as_str()));

        assert!(release(&shell, args(&["v1.0.0"])).is_err());
        assert_eq!(shell.read_file(CHANGELOG)?, changelog);
        release(&shell, args(&["v1.0.1"]))?;
        let output = shell.read_file(CHANGELOG)?;
        assert!(output.starts_with(&format!("# Change Log\n{UNRELEASED}## v1.0.1 (")));
        assert!(output.ends_with(history));
        assert!(output.find("First entry.").unwrap() < output.find("Second entry.").unwrap());
        assert!(output.find("Second entry.").unwrap() < output.find("Branch entry.").unwrap());
        assert!(output.contains("By @first-author, @second-author in [#1](https://github.com/gfx-rs/wgpu/pull/1), [#2](https://github.com/gfx-rs/wgpu/pull/2)."));
        assert_eq!(shell.read_dir(DIRECTORY)?.len(), 1);
        assert!(check(&shell, args(&["trunk"])).is_err());
        check(&shell, args(&["trunk", "--allow-released-changes"]))?;

        git(&["add", CHANGELOG, DIRECTORY])?;
        git(&["commit", "-m", "Assemble release notes"])?;
        let release_commit = git(&["rev-parse", "HEAD"])?;
        git(&["switch", "trunk"])?;
        git(&["cherry-pick", &release_commit])?;
        assert_eq!(shell.read_file(CHANGELOG)?, output);
        assert_eq!(shell.read_dir(DIRECTORY)?.len(), 1);
        Ok(())
    }

    #[test]
    fn release_requires_empty_unreleased() {
        let changelog = "# Change Log\n\n## Unreleased\n\n### Major changes\n";
        assert!(release_offset(changelog, "v31.0.0").is_err());
        let changelog = format!("# Change Log\n{UNRELEASED}### Major changes\n");
        assert!(release_offset(&changelog, "v31.0.0").is_err());
    }
}
