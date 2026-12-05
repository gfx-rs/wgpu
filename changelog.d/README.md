# Changelog fragments

Each user-visible change has a fragment: a file `changelog.d/<slug>.md` that holds one changelog entry. Do not add unreleased entries to `CHANGELOG.md`.

## Add a fragment

1. Run `cargo xtask changelog new`. It prompts for the category, area, slug, and entry.
   You can also give the arguments: `cargo xtask changelog new --category added --area metal --slug vertex-format --entry "Added a vertex format."`
2. To write more than one line, edit the file or run `cargo xtask changelog edit <slug>`.
3. Run `cargo xtask changelog preview <slug>` to validate and show the entry.
4. Add the fragment to your PR. Do not add the PR number or authors. The release tool finds them.

The slug must be unique. Use only letters, digits, `.`, `-`, and `_`. `README` is reserved.

## Format

A fragment starts with TOML between `+++` lines. The entry follows.

```markdown
+++
category = "added"
area = "metal"
+++

Added the `snorm10-10-10-2` vertex format on Metal.
```

| Key        | Required                | Value                                                                                                                                    |
| ---------- | ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `category` | Yes                     | `major`, `added`, `changes`, `bug-fixes`, `performance`, `documentation`, `dependency-updates`, `deno-webgpu`, `examples`, or `testing`. |
| `area`     | Yes, except for `major` | `general`, `naga`, `validation`, `dx12`, `vulkan`, `metal`, `gles`, `webgpu`, `emscripten`, or `hal`. Use `gles` for WebGL.              |
| `prs`      | No                      | PR numbers, such as `[123, 456]`. Default: the PR that added the fragment to trunk.                                                      |
| `authors`  | No                      | GitHub usernames without `@`, such as `["contributor"]`. Default: the authors of the PRs.                                                |

Do not add a list bullet or attribution to the entry. The tool adds them.
A `major` entry must start with a `####` heading.
Set `prs` if the entry describes a different PR or more than one PR. Set `authors` to credit different or more people.

Run `cargo xtask changelog --help` for all commands. For releases and backports, see the [release checklist](../docs/release-checklist.md).
